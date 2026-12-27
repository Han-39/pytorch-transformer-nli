"""High-level Chinese NLI inference pipeline (model + tokenizer + softmax)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch

from .model import (
    BertConfig,
    BertForSequenceClassification,
    LoadReport,
    load_pretrained_checkpoint,
)
from .tokenizer import BertTokenizer, Encoding

LABEL_ZH: Dict[str, str] = {
    "CONTRADICTION": "矛盾",
    "NEUTRAL": "中立",
    "ENTAILMENT": "蕴含",
    "LABEL_0": "类别 0",
    "LABEL_1": "类别 1",
    "LABEL_2": "类别 2",
}


@dataclass(frozen=True)
class Prediction:
    premise: str
    hypothesis: str
    label: str
    label_zh: str
    label_index: int
    confidence: float
    probabilities: Tuple[float, ...]  # ordered as pipeline.labels
    logits: Tuple[float, ...]
    tokens: Tuple[str, ...]
    truncated: bool


def resolve_device(device: Union[str, torch.device] = "auto") -> torch.device:
    if isinstance(device, torch.device):
        return device
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but this PyTorch installation has no usable CUDA device"
        )
    return resolved


class NLIPipeline:
    """Load the pretrained Chinese NLI checkpoint and predict NLI labels."""

    def __init__(
        self,
        model_dir: Union[str, Path],
        checkpoint: Optional[Union[str, Path]] = None,
        device: Union[str, torch.device] = "auto",
        max_length: Optional[int] = None,
        batch_size: int = 8,
        verbose: bool = False,
    ) -> None:
        self.model_dir = Path(model_dir)
        config_path = self.model_dir / "config.json"
        if not config_path.exists():
            raise FileNotFoundError(
                f"config.json not found in {self.model_dir}. "
                "Run `python download_checkpoint.py` first."
            )
        self.config = BertConfig.from_json(config_path)
        self.labels: Tuple[str, ...] = tuple(
            self.config.id2label[i] for i in range(self.config.num_labels)
        )
        self.zh_labels: Tuple[str, ...] = tuple(
            LABEL_ZH.get(label, label) for label in self.labels
        )

        position_limit = self.config.max_position_embeddings
        if max_length is None:
            effective_max_length = position_limit
        else:
            if max_length < 3:
                raise ValueError("max_length must be at least 3 for sentence pairs")
            effective_max_length = min(int(max_length), position_limit)
        self.max_length = effective_max_length
        self.batch_size = max(1, int(batch_size))

        self.tokenizer = BertTokenizer.from_pretrained(
            self.model_dir,
            max_length=self.max_length,
            vocab_limit=self.config.vocab_size,
        )
        self.model = BertForSequenceClassification(self.config)

        if checkpoint is None:
            candidates = [
                self.model_dir / "pytorch_model.bin",
                self.model_dir / "model.bin",
            ]
            checkpoint = next((p for p in candidates if p.exists()), None)
            if checkpoint is None:
                raise FileNotFoundError(
                    f"No pytorch_model.bin found in {self.model_dir}. "
                    "Run `python download_checkpoint.py` first."
                )
        self.checkpoint_path = Path(checkpoint)
        self.load_report: LoadReport = load_pretrained_checkpoint(
            self.model, self.checkpoint_path
        )

        self.device = resolve_device(device)
        self.model.to(self.device)
        self.model.eval()
        if verbose:
            print(f"loaded {self.load_report.num_tensors_loaded} tensors "
                  f"({self.load_report.num_parameters_loaded:,} parameters) "
                  f"from {self.checkpoint_path}")

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    def _tensors(
        self, encodings: Sequence[Encoding]
    ) -> Dict[str, torch.Tensor]:
        batch_size = len(encodings)
        max_len = max(len(enc.input_ids) for enc in encodings)
        input_ids = torch.full(
            (batch_size, max_len), self.tokenizer.pad_token_id, dtype=torch.long
        )
        token_type_ids = torch.zeros((batch_size, max_len), dtype=torch.long)
        attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)

        for row, enc in enumerate(encodings):
            length = len(enc.input_ids)
            input_ids[row, :length] = torch.tensor(enc.input_ids, dtype=torch.long)
            token_type_ids[row, :length] = torch.tensor(
                enc.token_type_ids, dtype=torch.long
            )
            attention_mask[row, :length] = torch.tensor(
                enc.attention_mask, dtype=torch.long
            )
        return {
            "input_ids": input_ids.to(self.device),
            "token_type_ids": token_type_ids.to(self.device),
            "attention_mask": attention_mask.to(self.device),
        }

    @torch.inference_mode()
    def predict_batch(self, pairs: Sequence[Tuple[str, str]]) -> List[Prediction]:
        """Predict NLI labels for a sequence of ``(premise, hypothesis)`` pairs."""
        if not pairs:
            return []
        predictions: List[Prediction] = []
        for start in range(0, len(pairs), self.batch_size):
            chunk = list(pairs[start : start + self.batch_size])
            encodings = [
                self.tokenizer.encode_pair(premise, hypothesis, max_length=self.max_length)
                for premise, hypothesis in chunk
            ]
            tensors = self._tensors(encodings)
            logits = self.model(**tensors).logits
            probabilities = torch.softmax(logits.float(), dim=-1)
            confidence, indices = probabilities.max(dim=-1)

            for row, (premise, hypothesis) in enumerate(chunk):
                label_index = int(indices[row].item())
                label = self.labels[label_index]
                predictions.append(
                    Prediction(
                        premise=premise,
                        hypothesis=hypothesis,
                        label=label,
                        label_zh=LABEL_ZH.get(label, label),
                        label_index=label_index,
                        confidence=float(confidence[row].item()),
                        probabilities=tuple(float(x) for x in probabilities[row].cpu()),
                        logits=tuple(float(x) for x in logits[row].cpu()),
                        tokens=tuple(encodings[row].tokens),
                        truncated=encodings[row].truncated,
                    )
                )
        return predictions

    def predict(self, premise: str, hypothesis: str) -> Prediction:
        return self.predict_batch([(premise, hypothesis)])[0]
