"""A dependency-free BERT WordPiece tokenizer for Chinese/English NLI pairs.

This implements the standard BERT text cleaning, CJK character spacing,
punctuation splitting, accent stripping and greedy longest-match WordPiece
tokenization.  It reads the plain ``vocab.txt`` distributed with the model.
"""

from __future__ import annotations

import json
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union


@dataclass(frozen=True)
class Encoding:
    input_ids: List[int]
    token_type_ids: List[int]
    attention_mask: List[int]
    tokens: List[str]
    truncated: bool = False


def _is_whitespace(char: str) -> bool:
    if char in " \t\n\r":
        return True
    return unicodedata.category(char) == "Zs"


def _is_control(char: str) -> bool:
    if char in "\t\n\r":
        return False
    return unicodedata.category(char) in ("Cc", "Cf")


def _is_punctuation(char: str) -> bool:
    cp = ord(char)
    if (
        33 <= cp <= 47
        or 58 <= cp <= 64
        or 91 <= cp <= 96
        or 123 <= cp <= 126
    ):
        return True
    return unicodedata.category(char).startswith("P")


def _is_chinese_char(cp: int) -> bool:
    return (
        0x4E00 <= cp <= 0x9FFF
        or 0x3400 <= cp <= 0x4DBF
        or 0x20000 <= cp <= 0x2A6DF
        or 0x2A700 <= cp <= 0x2B73F
        or 0x2B740 <= cp <= 0x2B81F
        or 0x2B820 <= cp <= 0x2CEAF
        or 0xF900 <= cp <= 0xFAFF
        or 0x2F800 <= cp <= 0x2FA1F
    )


def _tokenize_chinese_chars(text: str) -> str:
    output: List[str] = []
    for char in text:
        if _is_chinese_char(ord(char)):
            output.extend((" ", char, " "))
        else:
            output.append(char)
    return "".join(output)


def _clean_text(text: str) -> str:
    output: List[str] = []
    for char in text:
        cp = ord(char)
        if cp == 0 or cp == 0xFFFD or _is_control(char):
            continue
        # Keep a single space between non-CJK words; removing it here would
        # merge "Hello world" into one WordPiece token.  The later split()
        # discards repeated/leading/trailing whitespace.
        if _is_whitespace(char):
            if not output or output[-1] != " ":
                output.append(" ")
            continue
        output.append(char)
    return "".join(output)


class BertTokenizer:
    """BERT tokenizer for the ``[CLS] A [SEP] B [SEP]`` sentence-pair format."""

    def __init__(
        self,
        vocab: Dict[str, int],
        max_length: int = 512,
        do_lower_case: bool = True,
        strip_accents: Optional[bool] = None,
        vocab_limit: Optional[int] = None,
    ) -> None:
        required = ("[PAD]", "[UNK]", "[CLS]", "[SEP]")
        missing = [token for token in required if token not in vocab]
        if missing:
            raise ValueError(f"vocab is missing special tokens: {missing}")
        if vocab_limit is not None and vocab_limit <= max(vocab[t] for t in required):
            raise ValueError("vocab_limit is too small for the special tokens")

        self.vocab = dict(vocab)
        self.ids_to_tokens = {i: t for t, i in self.vocab.items()}
        self.max_length = max_length
        self.do_lower_case = do_lower_case
        self.strip_accents = do_lower_case if strip_accents is None else strip_accents
        self.vocab_limit = vocab_limit

        self.pad_token = "[PAD]"
        self.unk_token = "[UNK]"
        self.cls_token = "[CLS]"
        self.sep_token = "[SEP]"
        self.pad_token_id = self.vocab[self.pad_token]
        self.unk_token_id = self.vocab[self.unk_token]
        self.cls_token_id = self.vocab[self.cls_token]
        self.sep_token_id = self.vocab[self.sep_token]

    @classmethod
    def from_pretrained(
        cls,
        directory: Union[str, Path],
        max_length: int = 512,
        do_lower_case: bool = True,
        strip_accents: Optional[bool] = None,
        vocab_limit: Optional[int] = None,
    ) -> "BertTokenizer":
        directory = Path(directory)
        vocab_path = directory / "vocab.txt"
        with open(vocab_path, "r", encoding="utf-8") as f:
            tokens = [line.rstrip("\n\r") for line in f]
        vocab: Dict[str, int] = {}
        for idx, token in enumerate(tokens):
            if token and token not in vocab:
                vocab[token] = idx

        if vocab_limit is None:
            config_path = directory / "config.json"
            if config_path.exists():
                with open(config_path, "r", encoding="utf-8") as f:
                    vocab_limit = int(json.load(f).get("vocab_size", len(tokens)))
        return cls(
            vocab=vocab,
            max_length=max_length,
            do_lower_case=do_lower_case,
            strip_accents=strip_accents,
            vocab_limit=vocab_limit,
        )

    # -- basic tokenization -------------------------------------------------

    @staticmethod
    def _is_in_vocab(token: str, vocab: Dict[str, int], vocab_limit: Optional[int]) -> bool:
        idx = vocab.get(token)
        return idx is not None and (vocab_limit is None or idx < vocab_limit)

    def _basic_tokenize(self, text: str) -> List[str]:
        text = _clean_text(text)
        text = _tokenize_chinese_chars(text)
        split_tokens: List[str] = []

        for token in text.split():
            if self.do_lower_case:
                token = token.lower()
            if self.strip_accents:
                token = "".join(
                    c for c in unicodedata.normalize("NFD", token) if unicodedata.category(c) != "Mn"
                )
            current = ""
            for char in token:
                if _is_punctuation(char):
                    if current:
                        split_tokens.append(current)
                        current = ""
                    split_tokens.append(char)
                else:
                    current += char
            if current:
                split_tokens.append(current)
        return split_tokens

    def _wordpiece_tokenize(self, token: str) -> List[str]:
        if len(token) > 100:
            return [self.unk_token]

        chars = list(token)
        sub_tokens: List[str] = []
        start = 0
        while start < len(chars):
            end = len(chars)
            matched: Optional[str] = None
            while start < end:
                candidate = "".join(chars[start:end])
                if start > 0:
                    candidate = "##" + candidate
                if self._is_in_vocab(candidate, self.vocab, self.vocab_limit):
                    matched = candidate
                    break
                end -= 1
            if matched is None:
                return [self.unk_token]
            sub_tokens.append(matched)
            start = end
        return sub_tokens

    def tokenize(self, text: str) -> List[str]:
        """Split raw text into WordPiece tokens (without [CLS]/[SEP])."""
        result: List[str] = []
        for token in self._basic_tokenize(text):
            result.extend(self._wordpiece_tokenize(token))
        return result

    def convert_tokens_to_ids(self, tokens: Iterable[str]) -> List[int]:
        ids: List[int] = []
        for token in tokens:
            idx = self.vocab.get(token, self.unk_token_id)
            if self.vocab_limit is not None and idx >= self.vocab_limit:
                idx = self.unk_token_id
            ids.append(idx)
        return ids

    def convert_ids_to_tokens(self, ids: Iterable[int]) -> List[str]:
        return [self.ids_to_tokens.get(int(i), self.unk_token) for i in ids]

    # -- sentence-pair encoding --------------------------------------------

    def encode_pair(
        self,
        text_a: str,
        text_b: str,
        max_length: Optional[int] = None,
    ) -> Encoding:
        """Encode ``[CLS] text_a [SEP] text_b [SEP]`` with BERT segment ids.

        If the pair is too long, tokens are removed from the longer sequence
        first (the standard BERT pair-truncation rule), while keeping the
        three special tokens.  ``truncated`` records whether this happened.
        """

        limit = self.max_length if max_length is None else int(max_length)
        if limit < 3:
            raise ValueError("max_length must be at least 3 for a sentence pair")

        pieces_a = self.tokenize(text_a)
        pieces_b = self.tokenize(text_b)
        original_pieces = len(pieces_a) + len(pieces_b)
        budget = limit - 3
        while len(pieces_a) + len(pieces_b) > budget:
            if len(pieces_a) > len(pieces_b):
                pieces_a.pop()
            else:
                pieces_b.pop()

        tokens = [self.cls_token] + pieces_a + [self.sep_token] + pieces_b + [self.sep_token]
        token_type_ids = [0] * (len(pieces_a) + 2) + [1] * (len(pieces_b) + 1)
        return Encoding(
            input_ids=self.convert_tokens_to_ids(tokens),
            token_type_ids=token_type_ids,
            attention_mask=[1] * len(tokens),
            tokens=tokens,
            truncated=original_pieces > budget,
        )

    def encode(self, text: str, max_length: Optional[int] = None) -> Encoding:
        """Encode a single sentence as ``[CLS] text [SEP]``."""
        limit = self.max_length if max_length is None else int(max_length)
        if limit < 2:
            raise ValueError("max_length must be at least 2 for a single sentence")
        pieces = self.tokenize(text)
        truncated = len(pieces) > limit - 2
        pieces = pieces[: limit - 2]
        tokens = [self.cls_token] + pieces + [self.sep_token]
        return Encoding(
            input_ids=self.convert_tokens_to_ids(tokens),
            token_type_ids=[0] * len(tokens),
            attention_mask=[1] * len(tokens),
            tokens=tokens,
            truncated=truncated,
        )

    def batch_encode_pairs(
        self,
        pairs: Sequence[Tuple[str, str]],
        max_length: Optional[int] = None,
    ) -> List[Encoding]:
        return [self.encode_pair(a, b, max_length=max_length) for a, b in pairs]
