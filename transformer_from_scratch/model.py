"""A from-scratch PyTorch implementation of the BERT Transformer encoder.

Only the model math and parameter containers are implemented here.  There is
no dependency on ``transformers`` or ``timm``; the only checkpoint-specific
code is the explicit name translation in :func:`load_pretrained_checkpoint`.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class BertConfig:
    """The subset of the Hugging Face BERT config needed by this project."""

    vocab_size: int
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    intermediate_size: int
    hidden_act: str = "gelu"
    max_position_embeddings: int = 512
    type_vocab_size: int = 2
    layer_norm_eps: float = 1e-12
    hidden_dropout_prob: float = 0.1
    attention_probs_dropout_prob: float = 0.1
    pad_token_id: int = 0
    initializer_range: float = 0.02
    id2label: Dict[int, str] = field(
        default_factory=lambda: {0: "CONTRADICTION", 1: "NEUTRAL", 2: "ENTAILMENT"}
    )
    attention_head_size: int = 0  # optional, present in some exports; unused

    @property
    def num_labels(self) -> int:
        return len(self.id2label)

    @property
    def head_dim(self) -> int:
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        return self.hidden_size // self.num_attention_heads

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "BertConfig":
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        if raw.get("id2label"):
            id2label = {int(k): str(v) for k, v in raw["id2label"].items()}
        else:
            num_labels = int(raw.get("num_labels") or raw.get("_num_labels") or 3)
            id2label = {i: f"LABEL_{i}" for i in range(num_labels)}

        known = {
            "vocab_size",
            "hidden_size",
            "num_hidden_layers",
            "num_attention_heads",
            "intermediate_size",
            "hidden_act",
            "max_position_embeddings",
            "type_vocab_size",
            "layer_norm_eps",
            "hidden_dropout_prob",
            "attention_probs_dropout_prob",
            "pad_token_id",
            "initializer_range",
            "attention_head_size",
        }
        values = {k: raw[k] for k in known if k in raw}
        config = cls(**values, id2label=id2label)
        config.validate()
        return config

    def validate(self) -> None:
        if self.hidden_size <= 0 or self.num_attention_heads <= 0:
            raise ValueError("hidden_size and num_attention_heads must be positive")
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if self.hidden_act not in {"gelu", "relu", "tanh"}:
            raise ValueError(f"Unsupported hidden_act: {self.hidden_act!r}")
        if not 0 <= self.pad_token_id < self.vocab_size:
            raise ValueError("pad_token_id is outside the vocabulary")
        if self.num_labels != 3:
            raise ValueError(
                f"This NLI checkpoint must have 3 labels, got {self.num_labels}"
            )


# ---------------------------------------------------------------------------
# Transformer building blocks
# ---------------------------------------------------------------------------


class LayerNorm(nn.Module):
    """Layer normalization written with elementary tensor operations."""

    def __init__(self, hidden_size: int, eps: float = 1e-12) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.bias = nn.Parameter(torch.zeros(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        centered = x - mean
        variance = (centered * centered).mean(dim=-1, keepdim=True)
        normalized = centered / torch.sqrt(variance + self.eps)
        return normalized * self.weight + self.bias


def get_activation(name: str) -> nn.Module:
    if name == "gelu":
        # Exact GELU, as used by original BERT (torch.nn.functional.gelu default).
        return nn.GELU(approximate="none")
    if name == "relu":
        return nn.ReLU()
    if name == "tanh":
        return nn.Tanh()
    raise ValueError(f"Unsupported activation: {name!r}")


class SelfAttention(nn.Module):
    """Multi-head scaled dot-product self-attention.

    Q, K and V all come from the same hidden-state sequence.  Padding is
    excluded by adding a large negative value to the attention scores of key
    positions whose attention mask is zero.
    """

    def __init__(self, config: BertConfig) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.all_head_size = self.num_heads * self.head_dim
        self.q_proj = nn.Linear(config.hidden_size, self.all_head_size)
        self.k_proj = nn.Linear(config.hidden_size, self.all_head_size)
        self.v_proj = nn.Linear(config.hidden_size, self.all_head_size)
        self.dropout = nn.Dropout(config.attention_probs_dropout_prob)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, _ = x.shape
        # [B, L, H*D] -> [B, H, L, D]
        return x.view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(
        self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor]
    ) -> torch.Tensor:
        q = self._split_heads(self.q_proj(hidden_states))
        k = self._split_heads(self.k_proj(hidden_states))
        v = self._split_heads(self.v_proj(hidden_states))

        # [B, H, L, D] @ [B, H, D, L] -> [B, H, L, L]
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_dim)

        if attention_mask is not None:
            # attention_mask: [B, L], 1 = real token, 0 = padding
            key_mask = attention_mask[:, None, None, :].to(dtype=scores.dtype)
            scores = scores + (1.0 - key_mask) * torch.finfo(scores.dtype).min

        probs = torch.softmax(scores, dim=-1)
        probs = self.dropout(probs)
        context = torch.matmul(probs, v)  # [B, H, L, D]
        context = context.transpose(1, 2).contiguous()
        return context.view(hidden_states.shape[0], hidden_states.shape[1], self.all_head_size)


class FeedForward(nn.Module):
    """Position-wise two-layer MLP used inside every encoder layer."""

    def __init__(self, config: BertConfig) -> None:
        super().__init__()
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size)
        self.activation = get_activation(config.hidden_act)
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.dropout(self.activation(self.fc1(hidden_states))))


class TransformerEncoderLayer(nn.Module):
    """One post-LN Transformer encoder layer: attention block + FFN block."""

    def __init__(self, config: BertConfig) -> None:
        super().__init__()
        self.attention = SelfAttention(config)
        self.attention_out = nn.Linear(config.hidden_size, config.hidden_size)
        self.attention_dropout = nn.Dropout(config.hidden_dropout_prob)
        self.attention_norm = LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

        self.ffn = FeedForward(config)
        self.ffn_dropout = nn.Dropout(config.hidden_dropout_prob)
        self.ffn_norm = LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    def forward(
        self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor]
    ) -> torch.Tensor:
        # Sub-layer 1: self-attention, residual connection, layer norm.
        attention_output = self.attention(hidden_states, attention_mask)
        attention_output = self.attention_out(attention_output)
        hidden_states = self.attention_norm(
            hidden_states + self.attention_dropout(attention_output)
        )

        # Sub-layer 2: feed-forward network, residual connection, layer norm.
        ffn_output = self.ffn(hidden_states)
        hidden_states = self.ffn_norm(hidden_states + self.ffn_dropout(ffn_output))
        return hidden_states


class TransformerEncoder(nn.Module):
    def __init__(self, config: BertConfig) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [TransformerEncoderLayer(config) for _ in range(config.num_hidden_layers)]
        )

    def forward(
        self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor]
    ) -> torch.Tensor:
        for layer in self.layers:
            hidden_states = layer(hidden_states, attention_mask)
        return hidden_states


class BertEmbeddings(nn.Module):
    """Sum of word, position and segment embeddings, then LayerNorm."""

    def __init__(self, config: BertConfig) -> None:
        super().__init__()
        self.word_embeddings = nn.Embedding(
            config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id
        )
        self.position_embeddings = nn.Embedding(
            config.max_position_embeddings, config.hidden_size
        )
        self.token_type_embeddings = nn.Embedding(
            config.type_vocab_size, config.hidden_size
        )
        self.norm = LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(
        self,
        input_ids: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size, seq_len = input_ids.shape
        if token_type_ids is None:
            token_type_ids = torch.zeros_like(input_ids)
        if position_ids is None:
            position_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
            position_ids = position_ids.expand(batch_size, seq_len)

        embeddings = (
            self.word_embeddings(input_ids)
            + self.position_embeddings(position_ids)
            + self.token_type_embeddings(token_type_ids)
        )
        return self.dropout(self.norm(embeddings))


class BertPooler(nn.Module):
    """Take the [CLS] position and pass it through a tanh projection."""

    def __init__(self, config: BertConfig) -> None:
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.activation = nn.Tanh()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.activation(self.dense(hidden_states[:, 0]))


@dataclass
class SequenceClassifierOutput:
    loss: Optional[torch.Tensor]
    logits: torch.Tensor


class BertForSequenceClassification(nn.Module):
    """BERT encoder + [CLS] pooler + a linear NLI classification head."""

    def __init__(self, config: BertConfig) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.embeddings = BertEmbeddings(config)
        self.encoder = TransformerEncoder(config)
        self.pooler = BertPooler(config)
        self.classifier_dropout = nn.Dropout(config.hidden_dropout_prob)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.apply(self._init_weights)
        # Keep the padding embedding at zero also for a randomly initialised model.
        with torch.no_grad():
            self.embeddings.word_embeddings.weight[config.pad_token_id].zero_()

    def _init_weights(self, module: nn.Module) -> None:
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)
        elif isinstance(module, LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> SequenceClassifierOutput:
        if input_ids.dim() != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        batch_size, seq_len = input_ids.shape
        if seq_len > self.config.max_position_embeddings:
            raise ValueError(
                f"sequence length {seq_len} exceeds "
                f"max_position_embeddings={self.config.max_position_embeddings}"
            )
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        if attention_mask.shape != input_ids.shape:
            raise ValueError("attention_mask must have the same shape as input_ids")
        if (attention_mask.sum(dim=-1) == 0).any():
            raise ValueError("each sequence needs at least one real token")

        hidden_states = self.embeddings(input_ids, token_type_ids, position_ids)
        hidden_states = self.encoder(hidden_states, attention_mask)
        pooled = self.pooler(hidden_states)
        logits = self.classifier(self.classifier_dropout(pooled))

        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits, labels)
        return SequenceClassifierOutput(loss=loss, logits=logits)


# A convenient alias for this project.
BertForNLI = BertForSequenceClassification


# ---------------------------------------------------------------------------
# Pretrained checkpoint loading
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LoadReport:
    num_tensors_loaded: int
    num_parameters_loaded: int
    ignored_keys: Tuple[str, ...]


_LAYER_KEY_MAP = {
    "attention.self.query.": "attention.q_proj.",
    "attention.self.key.": "attention.k_proj.",
    "attention.self.value.": "attention.v_proj.",
    "attention.output.dense.": "attention_out.",
    "attention.output.LayerNorm.": "attention_norm.",
    "intermediate.dense.": "ffn.fc1.",
    "output.dense.": "ffn.fc2.",
    "output.LayerNorm.": "ffn_norm.",
}

# Saved buffers that are not learnable parameters and are recreated on the fly.
_IGNORED_BUFFER_KEYS = {
    "bert.embeddings.position_ids",
    "bert.embeddings.token_type_ids",
}


def convert_checkpoint_key(key: str) -> Optional[str]:
    """Translate a Hugging Face BERT NLI key to this module's state-dict key.

    Returns ``None`` for a known non-parameter buffer that is intentionally
    ignored.  Unknown keys are returned unchanged so strict loading reports them.
    """

    if key in _IGNORED_BUFFER_KEYS:
        return None
    if key.startswith("classifier."):
        return key
    if key.startswith("bert.embeddings.LayerNorm."):
        return "embeddings.norm." + key[len("bert.embeddings.LayerNorm.") :]
    if key.startswith("bert.embeddings."):
        return "embeddings." + key[len("bert.embeddings.") :]
    if key == "bert.pooler.dense.weight" or key == "bert.pooler.dense.bias":
        return "pooler.dense." + key.rsplit(".", 1)[-1]

    match = re.fullmatch(r"bert\.encoder\.layer\.(\d+)\.(.+)", key)
    if match:
        layer_index, rest = match.groups()
        for old_prefix, new_prefix in _LAYER_KEY_MAP.items():
            if rest.startswith(old_prefix):
                return f"encoder.layers.{layer_index}.{new_prefix}{rest[len(old_prefix):]}"
        return key

    return key


def _read_checkpoint_state(checkpoint_path: str) -> Dict[str, torch.Tensor]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if isinstance(checkpoint, dict):
        for wrapper in ("state_dict", "model_state_dict"):
            if wrapper in checkpoint and isinstance(checkpoint[wrapper], dict):
                checkpoint = checkpoint[wrapper]
                break
    if not isinstance(checkpoint, dict):
        raise TypeError("checkpoint must contain a state_dict mapping")
    return checkpoint


def load_pretrained_checkpoint(
    model: BertForSequenceClassification, checkpoint_path: Union[str, Path]
) -> LoadReport:
    """Load every parameter strictly from a Hugging Face BERT NLI checkpoint.

    The function fails loudly on missing, unexpected or shape-mismatched
    tensors rather than silently leaving random weights in the model.
    """

    raw_state = _read_checkpoint_state(str(checkpoint_path))
    mapped: Dict[str, torch.Tensor] = {}
    ignored: List[str] = []

    for key, tensor in raw_state.items():
        new_key = convert_checkpoint_key(key)
        if new_key is None:
            ignored.append(key)
            continue
        if not isinstance(tensor, torch.Tensor):
            ignored.append(key)
            continue
        mapped[new_key] = tensor

    expected = model.state_dict()
    missing = sorted(set(expected) - set(mapped))
    unexpected = sorted(set(mapped) - set(expected))
    if missing or unexpected:
        raise RuntimeError(
            "Checkpoint does not match the model. "
            f"Missing keys: {missing[:10]}{' ...' if len(missing) > 10 else ''}; "
            f"unexpected keys: {unexpected[:10]}{' ...' if len(unexpected) > 10 else ''}"
        )

    shape_errors = [
        f"{key}: checkpoint {tuple(mapped[key].shape)} vs model {tuple(expected[key].shape)}"
        for key in sorted(expected)
        if tuple(mapped[key].shape) != tuple(expected[key].shape)
    ]
    if shape_errors:
        raise RuntimeError("Parameter shape mismatch: " + "; ".join(shape_errors[:10]))

    # strict=True is intentional: all learnable parameters come from the file.
    model.load_state_dict(mapped, strict=True)
    num_parameters = sum(tensor.numel() for tensor in mapped.values())
    return LoadReport(
        num_tensors_loaded=len(mapped),
        num_parameters_loaded=num_parameters,
        ignored_keys=tuple(ignored),
    )
