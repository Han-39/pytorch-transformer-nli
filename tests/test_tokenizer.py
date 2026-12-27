"""Tokenizer tests against expected WordPiece output of the bundled vocabulary."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from transformer_from_scratch.tokenizer import BertTokenizer, _clean_text

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "pretrained" / "Erlangshen-Roberta-110M-NLI"


@unittest.skipUnless((MODEL_DIR / "vocab.txt").exists(), "pretrained vocabulary not downloaded")
class PretrainedTokenizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.vocab_limit = int(json.loads((MODEL_DIR / "config.json").read_text())["vocab_size"])
        cls.tokenizer = BertTokenizer.from_pretrained(MODEL_DIR)

    def test_clean_text_keeps_word_boundaries(self) -> None:
        self.assertEqual(_clean_text("  Hello\tworld\n"), " Hello world ")
        self.assertEqual(_clean_text("中文  测试"), "中文 测试")
        self.assertEqual(_clean_text("a\x00b\ufffd"), "ab")

    def test_chinese_pair_ids_masks_and_segment_ids(self) -> None:
        enc = self.tokenizer.encode_pair("今天的饭不好吃", "今天心情不好")
        expected_tokens = [
            "[CLS]", "今", "天", "的", "饭", "不", "好", "吃", "[SEP]",
            "今", "天", "心", "情", "不", "好", "[SEP]",
        ]
        expected_ids = [
            101, 791, 1921, 4638, 7649, 679, 1962, 1391, 102,
            791, 1921, 2552, 2658, 679, 1962, 102,
        ]
        self.assertEqual(enc.tokens, expected_tokens)
        self.assertEqual(enc.input_ids, expected_ids)
        self.assertEqual(enc.token_type_ids, [0] * 9 + [1] * 7)
        self.assertEqual(enc.attention_mask, [1] * 16)
        self.assertFalse(enc.truncated)

    def test_punctuation_lowercase_and_accents(self) -> None:
        # Reference: transformers.AutoTokenizer (BERT WordPiece) on the same vocab.
        self.assertEqual(
            self.tokenizer.tokenize("Hello, world! naïve café"),
            ["hello", ",", "world", "!", "na", "##ive", "cafe"],
        )
        self.assertEqual(
            self.tokenizer.convert_tokens_to_ids(["hello", ",", "world", "!", "na", "##ive", "cafe"]),
            [8701, 117, 8572, 106, 11469, 8857, 8377],
        )
        enc = self.tokenizer.encode_pair("Hello, world!", "naïve café")
        self.assertEqual(
            enc.input_ids,
            [101, 8701, 117, 8572, 106, 102, 11469, 8857, 8377, 102],
        )
        self.assertEqual(enc.token_type_ids, [0] * 6 + [1] * 4)

    def test_wordpiece_unknown_handling(self) -> None:
        self.assertEqual(self.tokenizer.tokenize("龘龘龘龘龘龘龘"), ["[UNK]"] * 7)
        self.assertNotIn("龘", self.tokenizer.vocab)
        self.assertEqual(self.tokenizer.tokenize("a" * 101), ["[UNK]"])
        self.assertEqual(self.tokenizer.tokenize("😀"), ["[UNK]"])
        # The last two real vocabulary lines are valid subword pieces (<21128).
        self.assertEqual(self.tokenizer.convert_tokens_to_ids(["##😂", "##😎"]), [21126, 21127])
        self.assertTrue(all(i < self.vocab_limit for i in self.tokenizer.encode("x😎 test").input_ids))
        # A malformed/extended vocabulary can never send ids past config.vocab_size.
        extended = BertTokenizer(
            vocab={**self.tokenizer.vocab, "##beyond_model": self.vocab_limit},
            vocab_limit=self.vocab_limit,
        )
        self.assertEqual(extended.convert_tokens_to_ids(["##beyond_model"]), [extended.unk_token_id])
        self.assertFalse(extended._is_in_vocab("##beyond_model", extended.vocab, extended.vocab_limit))

    def test_pair_truncation_and_specials(self) -> None:
        enc = self.tokenizer.encode_pair("一二三四五六", "七八", max_length=8)
        self.assertEqual(len(enc.input_ids), 8)
        self.assertEqual(enc.input_ids[0], 101)
        self.assertEqual(enc.tokens.count("[SEP]"), 2)
        self.assertEqual(enc.tokens.index("[SEP]"), 4)  # [CLS] + 3 premise tokens + [SEP] + 2 hypothesis + [SEP]
        self.assertEqual(enc.token_type_ids, [0] * 5 + [1] * 3)
        self.assertEqual(enc.attention_mask, [1] * 8)
        self.assertTrue(enc.truncated)

        short = self.tokenizer.encode_pair("一", "二")
        self.assertEqual(short.tokens, ["[CLS]", "一", "[SEP]", "二", "[SEP]"])
        self.assertFalse(short.truncated)
        empty = self.tokenizer.encode_pair("", "")
        self.assertEqual(empty.tokens, ["[CLS]", "[SEP]", "[SEP]"])
        self.assertEqual(empty.token_type_ids, [0, 0, 1])

    def test_encode_and_batch_helpers(self) -> None:
        enc = self.tokenizer.encode("你好")
        self.assertEqual(enc.tokens, ["[CLS]", "你", "好", "[SEP]"])
        self.assertEqual(enc.token_type_ids, [0, 0, 0, 0])
        long = self.tokenizer.encode("一二三四五", max_length=4)
        self.assertEqual(len(long.input_ids), 4)
        self.assertTrue(long.truncated)
        pairs = [("一", "二"), ("三", "四")]
        batch = self.tokenizer.batch_encode_pairs(pairs)
        self.assertEqual(batch, [self.tokenizer.encode_pair(*pair) for pair in pairs])
        self.assertEqual(self.tokenizer.batch_encode_pairs([]), [])

    def test_invalid_limits(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least 3"):
            self.tokenizer.encode_pair("a", "b", max_length=2)
        with self.assertRaisesRegex(ValueError, "at least 2"):
            self.tokenizer.encode("a", max_length=1)


if __name__ == "__main__":
    unittest.main()
