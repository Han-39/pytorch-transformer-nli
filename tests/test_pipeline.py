"""End-to-end tests: tokenizer -> from-scratch BERT -> NLI prediction."""

from __future__ import annotations

import unittest
from pathlib import Path

import torch

from transformer_from_scratch.pipeline import NLIPipeline
from run_nli import DEMOS, prediction_to_json

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "pretrained" / "Erlangshen-Roberta-110M-NLI"


@unittest.skipUnless(
    (MODEL_DIR / "pytorch_model.bin").exists(), "pretrained checkpoint not downloaded"
)
class PretrainedPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.pipeline = NLIPipeline(MODEL_DIR, device="cpu", batch_size=8)

    def test_checkpoint_is_fully_loaded(self) -> None:
        report = self.pipeline.load_report
        self.assertEqual(report.num_tensors_loaded, 201)
        self.assertEqual(report.num_parameters_loaded, 102_269_955)
        self.assertEqual(self.pipeline.num_parameters, 102_269_955)
        self.assertEqual(report.ignored_keys, ("bert.embeddings.position_ids",))
        self.assertEqual(
            self.pipeline.labels, ("CONTRADICTION", "NEUTRAL", "ENTAILMENT")
        )
        self.assertEqual(self.pipeline.zh_labels, ("矛盾", "中立", "蕴含"))
        self.assertFalse(self.pipeline.model.training)

        # Spot-check that weights were copied into the corresponding layer.
        raw = torch.load(MODEL_DIR / "pytorch_model.bin", map_location="cpu", weights_only=True)
        self.assertTrue(
            torch.equal(
                self.pipeline.model.encoder.layers[0].attention.q_proj.weight,
                raw["bert.encoder.layer.0.attention.self.query.weight"],
            )
        )
        self.assertTrue(
            torch.equal(
                self.pipeline.model.classifier.weight, raw["classifier.weight"]
            )
        )

    def test_six_manual_examples(self) -> None:
        pairs = [(premise, hypothesis) for premise, hypothesis, _ in DEMOS]
        predictions = self.pipeline.predict_batch(pairs)
        self.assertEqual(len(predictions), len(DEMOS))
        for (premise, hypothesis, expected), prediction in zip(DEMOS, predictions):
            self.assertEqual(prediction.premise, premise)
            self.assertEqual(prediction.hypothesis, hypothesis)
            self.assertEqual(prediction.label, expected)
            self.assertEqual(prediction.label_index, self.pipeline.labels.index(expected))
            self.assertEqual(prediction.label_zh, self.pipeline.zh_labels[prediction.label_index])
            self.assertGreater(prediction.confidence, 0.80)
            self.assertAlmostEqual(sum(prediction.probabilities), 1.0, places=5)
            self.assertEqual(max(range(3), key=prediction.probabilities.__getitem__), prediction.label_index)
            self.assertLessEqual(len(prediction.tokens), 512)
            self.assertFalse(prediction.truncated)

    def test_batch_with_padding_matches_single_predictions(self) -> None:
        pairs = [
            ("猫在睡觉。", "猫在休息。"),
            ("这家超市的商品价格很高，尤其是水果和蔬菜，比附近的商店贵了不少。", "这家超市的商品价格很便宜。"),
            ("小红打算周末去爬山。", "小红有一个哥哥。"),
        ]
        batched = self.pipeline.predict_batch(pairs)
        for pair, batch_prediction in zip(pairs, batched):
            single = self.pipeline.predict(*pair)
            self.assertEqual(batch_prediction.label, single.label)
            self.assertEqual(len(batch_prediction.tokens), len(single.tokens))
            for a, b in zip(batch_prediction.logits, single.logits):
                self.assertAlmostEqual(a, b, places=4)
            for a, b in zip(batch_prediction.probabilities, single.probabilities):
                self.assertAlmostEqual(a, b, places=5)

    def test_empty_batch(self) -> None:
        self.assertEqual(self.pipeline.predict_batch([]), [])

    def test_max_length_truncation(self) -> None:
        short = NLIPipeline(MODEL_DIR, device="cpu", max_length=8)
        prediction = short.predict("小明每天早上都会喝一杯牛奶。", "小明有早上喝牛奶的习惯。")
        self.assertEqual(len(prediction.tokens), 8)
        self.assertEqual(short.max_length, 8)
        self.assertTrue(prediction.truncated)
        self.assertEqual(prediction.tokens[0], "[CLS]")
        self.assertEqual(prediction.tokens[-1], "[SEP]")

    def test_json_export(self) -> None:
        prediction = self.pipeline.predict("小明每天早上都会喝一杯牛奶。", "小明有早上喝牛奶的习惯。")
        payload = prediction_to_json(prediction, self.pipeline.labels)
        self.assertEqual(payload["label"], "ENTAILMENT")
        self.assertEqual(payload["label_zh"], "蕴含")
        self.assertEqual(set(payload["probabilities"]), set(self.pipeline.labels))
        self.assertAlmostEqual(sum(payload["probabilities"].values()), 1.0, places=5)
        self.assertEqual(len(payload["logits"]), 3)
        self.assertEqual(payload["tokens"][0], "[CLS]")
        self.assertFalse(payload["truncated"])


if __name__ == "__main__":
    unittest.main()
