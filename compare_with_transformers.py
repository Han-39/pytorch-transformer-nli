#!/usr/bin/env python
"""Optional numerical check against the official Hugging Face implementation.

This is NOT part of the runtime path.  Install ``transformers`` in a separate
environment (or pass an extracted wheel directory with ``--reference-deps``) to
check that the from-scratch tokenizer and model match the reference checkpoint.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Sequence

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "pretrained" / "Erlangshen-Roberta-110M-NLI"


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare against Hugging Face Transformers")
    parser.add_argument("--model-dir", default=str(MODEL_DIR))
    parser.add_argument(
        "--reference-deps",
        default=None,
        help="可选：放置 transformers/tokenizers 等参考依赖的额外目录",
    )
    args = parser.parse_args(argv)
    if args.reference_deps:
        sys.path.insert(0, str(Path(args.reference_deps).resolve()))
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        print("缺少参考依赖。请先运行: python -m pip install transformers==4.46.3")
        print(f"原始错误: {exc}")
        return 2

    from run_nli import DEMOS
    from transformer_from_scratch.pipeline import NLIPipeline

    model_dir = str(Path(args.model_dir).resolve())
    hf_tokenizer = AutoTokenizer.from_pretrained(model_dir)
    hf_model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
    ours = NLIPipeline(model_dir, device="cpu")

    pairs: List[tuple[str, str]] = [(p, h) for p, h, _ in DEMOS]
    pairs += [
        ("The cat is sleeping on the sofa.", "The cat is resting."),
        ("naïve café — A/B testing!", "a naive cafe and AB testing"),
        ("猫在睡觉。", "狗在门口。"),
    ]

    max_abs_logit_diff = 0.0
    for premise, hypothesis in pairs:
        reference = hf_tokenizer(
            premise,
            hypothesis,
            return_tensors="pt",
            truncation=True,
            max_length=ours.max_length,
        )
        encoding = ours.tokenizer.encode_pair(premise, hypothesis)
        if ours.labels != tuple(hf_model.config.id2label[i] for i in range(3)):
            raise AssertionError("id2label mapping differs from the reference")
        if reference["input_ids"][0].tolist() != encoding.input_ids:
            raise AssertionError(f"input_ids differ for {premise!r} / {hypothesis!r}")
        if reference["token_type_ids"][0].tolist() != encoding.token_type_ids:
            raise AssertionError(f"token_type_ids differ for {premise!r} / {hypothesis!r}")
        if reference["attention_mask"][0].tolist() != encoding.attention_mask:
            raise AssertionError(f"attention_mask differs for {premise!r} / {hypothesis!r}")
        with torch.inference_mode():
            reference_logits = hf_model(**reference).logits.float()
        ours_logits = torch.tensor(ours.predict(premise, hypothesis).logits, dtype=torch.float32)
        max_abs_logit_diff = max(
            max_abs_logit_diff, float((reference_logits[0] - ours_logits).abs().max())
        )

    probes = [
        "",
        "Hello, world! / naïve café",
        "小明每天早上都会喝一杯牛奶。",
        "x😂 x😎 😀 龘 喵",
        "ＡＢＣ　１２３\t换行\n空格",
        "A\u0301 B",
        "cannot believe this is 100% legitimate... e.g. U.S.A.",
        "multi   spaces\tand\ttabs",
        "中文English混合123，标点。！？",
        "长" * 110,
    ]
    for text in probes:
        reference_ids = hf_tokenizer(text, add_special_tokens=True)["input_ids"]
        our_ids = ours.tokenizer.encode(text, max_length=ours.max_length).input_ids
        if reference_ids != our_ids:
            raise AssertionError(f"tokenizer mismatch for {text!r}: {reference_ids} != {our_ids}")

    print(f"通过：{len(pairs)} 组句对的 token IDs / segment IDs / mask 与 HF 完全一致")
    print(f"通过：{len(probes)} 条边界文本的 tokenizer 输出与 HF 完全一致")
    print(f"通过：{len(pairs)} 组句对的 logits 最大绝对误差 = {max_abs_logit_diff:.3e}")
    print("说明：本脚本仅供核对，主程序运行时不需要 transformers。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
