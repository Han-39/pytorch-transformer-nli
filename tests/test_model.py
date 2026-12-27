"""Unit tests for the hand-written Transformer blocks and strict loader."""

from __future__ import annotations

import copy
import shutil
import unittest
import uuid
from pathlib import Path

import torch
import torch.nn.functional as F

from transformer_from_scratch.model import (
    BertConfig,
    BertForSequenceClassification,
    LayerNorm,
    load_pretrained_checkpoint,
)


def tiny_config(**overrides) -> BertConfig:
    values = dict(
        vocab_size=64,
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=32,
        max_position_embeddings=24,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
    )
    values.update(overrides)
    return BertConfig(**values)


class TransformerBlockTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(7)
        self.config = tiny_config()
        self.model = BertForSequenceClassification(self.config).eval()

    def test_layer_norm_matches_torch_reference(self) -> None:
        layer = LayerNorm(16, eps=1e-12).eval()
        with torch.no_grad():
            layer.weight.uniform_(0.5, 1.5)
            layer.bias.uniform_(-0.2, 0.2)
        x = torch.randn(2, 5, 16)
        expected = F.layer_norm(x, (16,), layer.weight, layer.bias, eps=1e-12)
        torch.testing.assert_close(layer(x), expected, atol=1e-6, rtol=1e-5)

    def test_forward_logits_loss_and_gradients(self) -> None:
        input_ids = torch.tensor([[1, 5, 6, 2, 0, 0], [1, 7, 8, 9, 2, 0]])
        attention_mask = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 0]])
        token_type_ids = torch.tensor([[0, 0, 0, 0, 0, 0], [0, 0, 0, 1, 1, 0]])
        labels = torch.tensor([2, 0])

        output = self.model(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            labels=labels,
        )
        self.assertEqual(tuple(output.logits.shape), (2, 3))
        self.assertTrue(torch.isfinite(output.logits).all())
        torch.testing.assert_close(output.loss, F.cross_entropy(output.logits, labels))

        self.model.train()
        self.model.zero_grad(set_to_none=True)
        loss = self.model(input_ids, attention_mask=attention_mask, labels=labels).loss
        loss.backward()
        for name, parameter in self.model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)

    def test_right_padding_does_not_change_logits(self) -> None:
        # Same tokens, one unpadded and one padded with masked garbage positions.
        ids = torch.tensor([[1, 5, 6, 7, 2]])
        types = torch.tensor([[0, 0, 0, 1, 1]])
        mask = torch.ones_like(ids)
        with torch.no_grad():
            unpadded = self.model(ids, attention_mask=mask, token_type_ids=types).logits

        padded_ids = torch.tensor([[1, 5, 6, 7, 2, 9, 11, 12], [1, 4, 2, 0, 0, 0, 0, 0]])
        padded_mask = torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0], [1, 1, 1, 0, 0, 0, 0, 0]])
        padded_types = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0, 0, 0]])
        with torch.no_grad():
            padded = self.model(
                padded_ids, attention_mask=padded_mask, token_type_ids=padded_types
            ).logits[0]
        torch.testing.assert_close(padded, unpadded[0], atol=1e-5, rtol=1e-5)

        # Changing token ids in masked positions must not influence the result.
        changed = padded_ids.clone()
        changed[0, 5:] = torch.tensor([3, 13, 4])
        with torch.no_grad():
            changed_logits = self.model(
                changed, attention_mask=padded_mask, token_type_ids=padded_types
            ).logits[0]
        torch.testing.assert_close(changed_logits, padded, atol=1e-6, rtol=1e-5)

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaisesRegex(ValueError, "max_position_embeddings"):
            self.model(torch.ones((1, 25), dtype=torch.long))
        with self.assertRaisesRegex(ValueError, "attention_mask"):
            self.model(torch.ones((1, 4), dtype=torch.long), attention_mask=torch.ones(1, 3))
        with self.assertRaisesRegex(ValueError, "at least one real token"):
            self.model(torch.ones((1, 4), dtype=torch.long), attention_mask=torch.zeros(1, 4))
        with self.assertRaisesRegex(ValueError, "divisible"):
            BertConfig(**{**vars(tiny_config()), "hidden_size": 15}).validate()


class CheckpointLoaderTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(11)
        self.config = tiny_config()
        self.source = BertForSequenceClassification(self.config).eval()
        self.state = copy.deepcopy(self.source.state_dict())
        # Use a normal directory inside the project (rather than tempfile's
        # 0700 mkdtemp directory) so this also works in a restricted sandbox.
        self.tmp = Path(__file__).resolve().parent / f"_tmp_{uuid.uuid4().hex}"
        self.tmp.mkdir()
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def save(self, state, name: str = "weights.pt") -> Path:
        path = self.tmp / name
        torch.save(state, path)
        return path

    def test_strict_load_copies_every_tensor(self) -> None:
        torch.manual_seed(99)
        target = BertForSequenceClassification(self.config).eval()
        path = self.save(self.state)
        report = load_pretrained_checkpoint(target, path)
        self.assertEqual(report.num_tensors_loaded, len(self.state))
        self.assertEqual(
            report.num_parameters_loaded,
            sum(value.numel() for value in self.state.values()),
        )
        self.assertEqual(report.ignored_keys, ())
        for key, expected in self.state.items():
            self.assertTrue(torch.equal(dict(target.named_parameters())[key], expected), key)
        ids = torch.tensor([[1, 8, 2]])
        with torch.no_grad():
            expected_logits = self.source(ids).logits
            actual_logits = target(ids).logits
        torch.testing.assert_close(actual_logits, expected_logits, atol=0, rtol=0)

    def test_strict_load_rejects_missing_key(self) -> None:
        state = copy.deepcopy(self.state)
        state.pop("encoder.layers.0.attention.q_proj.bias")
        path = self.save(state)
        with self.assertRaisesRegex(RuntimeError, "Missing keys"):
            load_pretrained_checkpoint(BertForSequenceClassification(self.config), path)

    def test_strict_load_rejects_unexpected_key(self) -> None:
        state = copy.deepcopy(self.state)
        state["bert.not_a_real_weight"] = torch.zeros(1)
        path = self.save(state)
        with self.assertRaisesRegex(RuntimeError, "unexpected keys"):
            load_pretrained_checkpoint(BertForSequenceClassification(self.config), path)

    def test_strict_load_rejects_wrong_shape(self) -> None:
        state = copy.deepcopy(self.state)
        state["classifier.bias"] = torch.zeros(4)
        path = self.save(state)
        with self.assertRaisesRegex(RuntimeError, "shape mismatch"):
            load_pretrained_checkpoint(BertForSequenceClassification(self.config), path)

    def test_ignores_non_parameter_position_buffer(self) -> None:
        state = copy.deepcopy(self.state)
        state["bert.embeddings.position_ids"] = torch.arange(
            self.config.max_position_embeddings
        ).reshape(1, -1)
        path = self.save(state)
        report = load_pretrained_checkpoint(BertForSequenceClassification(self.config), path)
        self.assertEqual(report.ignored_keys, ("bert.embeddings.position_ids",))
        self.assertEqual(report.num_tensors_loaded, len(self.state))


if __name__ == "__main__":
    unittest.main()
