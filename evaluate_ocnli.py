#!/usr/bin/env python
"""Evaluate the from-scratch NLI model on the OCNLI development set.

The CSV is the UTF-8 conversion of the CLUE OCNLI ``dev.json`` file from
https://huggingface.co/datasets/Fred666/ocnli .  Its numeric labels are
0=entailment, 1=neutral, 2=contradiction, while the pretrained model's head
uses 0=contradiction, 1=neutral, 2=entailment.  The mapping is explicit below.

Examples:
    python evaluate_ocnli.py --limit 1000
    python evaluate_ocnli.py --limit 0 --batch-size 64 --output evaluation/results.json
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from transformer_from_scratch.pipeline import NLIPipeline, Prediction

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_DIR = ROOT / "pretrained" / "Erlangshen-Roberta-110M-NLI"
DEFAULT_DATA = ROOT / "evaluation" / "ocnli" / "ocnli_test_std.csv"

# OCNLI CSV label -> canonical NLI label.
OCNLI_LABELS: Dict[str, str] = {
    "0": "ENTAILMENT",
    "1": "NEUTRAL",
    "2": "CONTRADICTION",
}


def load_ocnli(path: Path) -> List[Tuple[str, str, str]]:
    """Return (premise, hypothesis, canonical_label) rows from the CSV."""
    rows: List[Tuple[str, str, str]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"premise", "hypothesis", "label"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"CSV must contain columns {sorted(required)}")
        for line_no, row in enumerate(reader, start=2):
            label = row["label"].strip()
            if label not in OCNLI_LABELS:
                raise ValueError(f"line {line_no}: unknown OCNLI label {label!r}")
            premise = row["premise"].strip()
            hypothesis = row["hypothesis"].strip()
            if not premise or not hypothesis:
                raise ValueError(f"line {line_no}: empty premise or hypothesis")
            rows.append((premise, hypothesis, OCNLI_LABELS[label]))
    if not rows:
        raise ValueError(f"no examples found in {path}")
    return rows


def select_rows(
    rows: Sequence[Tuple[str, str, str]], limit: int, seed: int
) -> List[Tuple[str, str, str]]:
    """Take all rows (limit=0) or a seeded, label-stratified subsample."""
    if limit <= 0 or limit >= len(rows):
        return list(rows)
    groups: Dict[str, List[Tuple[str, str, str]]] = {}
    for row in rows:
        groups.setdefault(row[2], []).append(row)
    rng = random.Random(seed)
    for group in groups.values():
        rng.shuffle(group)
    order = sorted(groups)
    quotas = {label: limit // len(order) for label in order}
    for i in range(limit % len(order)):
        quotas[order[i]] += 1
    selected: List[Tuple[str, str, str]] = []
    for label in order:
        selected.extend(groups[label][: quotas[label]])
    rng.shuffle(selected)
    return selected


def compute_metrics(
    gold: Sequence[str], predicted: Sequence[str], label_names: Sequence[str]
) -> dict:
    """Accuracy, macro F1 and a row=gold/column=predicted confusion matrix."""
    n = len(gold)
    if n == 0 or len(predicted) != n:
        raise ValueError("gold and predicted must have the same non-zero length")
    accuracy = sum(g == p for g, p in zip(gold, predicted)) / n
    per_label: Dict[str, Dict[str, float]] = {}
    for label in label_names:
        tp = sum(g == label and p == label for g, p in zip(gold, predicted))
        fp = sum(g != label and p == label for g, p in zip(gold, predicted))
        fn = sum(g == label and p != label for g, p in zip(gold, predicted))
        support = tp + fn
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / support if support else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        per_label[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
    macro_f1 = sum(per_label[label]["f1"] for label in label_names) / len(label_names)
    confusion: Dict[str, Dict[str, int]] = {}
    for g in label_names:
        confusion[g] = {p: 0 for p in label_names}
    for g, p in zip(gold, predicted):
        confusion[g][p] += 1
    return {
        "examples": n,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "per_label": per_label,
        "confusion_matrix": confusion,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="在 OCNLI 开发集上评估中文 NLI 模型")
    parser.add_argument("--data", default=str(DEFAULT_DATA), help="OCNLI CSV 路径")
    parser.add_argument("--limit", type=int, default=1000, help="评估条数；0 表示全部（默认 1000）")
    parser.add_argument("--seed", type=int, default=2026, help="分层抽样随机种子")
    parser.add_argument("--batch-size", type=int, default=32, help="推理批大小")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--output", default=None, help="可选：把逐条预测和指标写入 JSON")
    args = parser.parse_args(argv)

    try:
        rows = load_ocnli(Path(args.data))
    except (OSError, ValueError) as exc:
        print(f"数据加载失败: {exc}", file=sys.stderr)
        return 2
    selected = select_rows(rows, args.limit, args.seed)

    try:
        pipeline = NLIPipeline(
            args.model_dir,
            device=args.device,
            max_length=args.max_length,
            batch_size=args.batch_size,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"模型加载失败: {exc}", file=sys.stderr)
        return 2

    # Length bucketing keeps padding short.  Restore the original order before
    # scoring so predictions can be matched to their gold labels correctly.
    order = sorted(
        range(len(selected)),
        key=lambda i: len(selected[i][0]) + len(selected[i][1]),
    )
    pairs = [(selected[i][0], selected[i][1]) for i in order]
    started = time.perf_counter()
    predictions_in_order = pipeline.predict_batch(pairs)
    elapsed = time.perf_counter() - started
    predictions_by_index = dict(zip(order, predictions_in_order))
    predictions: List[Prediction] = [
        predictions_by_index[i] for i in range(len(selected))
    ]

    gold = [row[2] for row in selected]
    pred = [p.label for p in predictions]
    metrics = compute_metrics(gold, pred, pipeline.labels)

    print(f"数据集: OCNLI 开发集 ({Path(args.data)})")
    print(f"模型参数量: {pipeline.num_parameters:,} | 设备: {pipeline.device}")
    print(
        f"评估: {metrics['examples']}/{len(rows)} 条 | "
        f"batch={args.batch_size} | 用时 {elapsed:.2f}s "
        f"({metrics['examples'] / elapsed:.1f} 条/秒)"
    )
    print(f"准确率: {metrics['accuracy'] * 100:.2f}%")
    print(f"宏平均 F1: {metrics['macro_f1'] * 100:.2f}%")
    print("\n各类别指标:")
    for label in pipeline.labels:
        m = metrics["per_label"][label]
        print(
            f"  {label:<13} P={m['precision'] * 100:5.2f}% "
            f"R={m['recall'] * 100:5.2f}% F1={m['f1'] * 100:5.2f}% "
            f"support={int(m['support'])}"
        )
    print("\n混淆矩阵（行=真实标签，列=预测标签）:")
    header = " " * 15 + "".join(f"{label:>15}" for label in pipeline.labels)
    print(header)
    for label in pipeline.labels:
        counts = metrics["confusion_matrix"][label]
        print(
            f"{label:<15}"
            + "".join(f"{counts[p]:>15}" for p in pipeline.labels)
        )

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "dataset": "OCNLI development set (CLUE; CSV conversion Fred666/ocnli)",
            "dataset_path": str(Path(args.data)),
            "total_rows": len(rows),
            "evaluated_rows": len(selected),
            "sampling": "all" if (args.limit <= 0 or args.limit >= len(rows)) else "stratified",
            "seed": args.seed,
            "batch_size": args.batch_size,
            "elapsed_seconds": elapsed,
            "device": str(pipeline.device),
            "label_order": list(pipeline.labels),
            "metrics": metrics,
            "predictions": [
                {
                    "premise": p.premise,
                    "hypothesis": p.hypothesis,
                    "gold": g,
                    "predicted": p.label,
                    "confidence": p.confidence,
                    "probabilities": list(p.probabilities),
                    "truncated": p.truncated,
                }
                for p, g in zip(predictions, gold)
            ],
        }
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print(f"\n结果已写入: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
