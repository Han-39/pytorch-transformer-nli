#!/usr/bin/env python
"""Run Chinese natural language inference with a from-scratch PyTorch model.

Examples:
    python run_nli.py
    python run_nli.py --premise "这家超市的商品价格很高。" --hypothesis "这家超市的商品价格很便宜。"
    python run_nli.py --interactive
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from transformer_from_scratch.pipeline import LABEL_ZH, NLIPipeline, Prediction

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_DIR = ROOT / "pretrained" / "Erlangshen-Roberta-110M-NLI"

# Small, manually written sanity-check examples (not a benchmark).
DEMOS: Sequence[Tuple[str, str, str]] = (
    (
        "小明每天早上都会喝一杯牛奶。",
        "小明有早上喝牛奶的习惯。",
        "ENTAILMENT",
    ),
    (
        "这只狗在院子里追着球跑。",
        "这只狗在院子里玩球。",
        "ENTAILMENT",
    ),
    (
        "这家超市的商品价格很高。",
        "这家超市的商品价格很便宜。",
        "CONTRADICTION",
    ),
    (
        "他花了三个小时才修好自行车。",
        "他用了不到一个小时就修好了自行车。",
        "CONTRADICTION",
    ),
    (
        "小红打算周末去爬山。",
        "小红有一个哥哥。",
        "NEUTRAL",
    ),
    (
        "这家餐厅的菜很好吃，价格也不贵。",
        "这家餐厅在市中心。",
        "NEUTRAL",
    ),
)


def probability_text(
    prediction: Prediction, labels: Sequence[str], zh_labels: Sequence[str]
) -> str:
    return " | ".join(
        f"{zh_label} {label}: {prob * 100:.2f}%"
        for label, zh_label, prob in zip(
            labels, zh_labels, prediction.probabilities
        )
    )


def print_prediction(
    prediction: Prediction,
    labels: Sequence[str],
    zh_labels: Sequence[str],
    index: Optional[int] = None,
    reference_label: Optional[str] = None,
    show_tokens: bool = False,
) -> None:
    prefix = f"[{index}] " if index is not None else ""
    print(
        f"{prefix}预测: {prediction.label_zh} ({prediction.label}) | "
        f"置信度: {prediction.confidence * 100:.2f}%"
    )
    print(f"  前提: {prediction.premise}")
    print(f"  假设: {prediction.hypothesis}")
    print(f"  概率: {probability_text(prediction, labels, zh_labels)}")
    if reference_label is not None:
        match = "一致" if prediction.label == reference_label else "不一致"
        print(
            f"  参考标签: {reference_label} ({LABEL_ZH.get(reference_label, reference_label)})"
            f" -> {match}"
        )
    if prediction.truncated:
        print("  注意: 输入超过最大长度，已按 BERT 规则截断。")
    if show_tokens:
        print(f"  词元数: {len(prediction.tokens)} | 词元: {' '.join(prediction.tokens)}")


def prediction_to_json(
    prediction: Prediction, labels: Sequence[str]
) -> dict:
    return {
        "premise": prediction.premise,
        "hypothesis": prediction.hypothesis,
        "label": prediction.label,
        "label_zh": prediction.label_zh,
        "confidence": prediction.confidence,
        "probabilities": {
            label: probability
            for label, probability in zip(labels, prediction.probabilities)
        },
        "logits": list(prediction.logits),
        "truncated": prediction.truncated,
        "tokens": list(prediction.tokens),
    }


def run_interactive(
    pipeline: NLIPipeline, show_tokens: bool, as_json: bool
) -> None:
    print("交互式中文 NLI（输入空前提退出）")
    while True:
        try:
            premise = input("\n前提 > ").strip()
            if not premise:
                break
            hypothesis = input("假设 > ").strip()
            if not hypothesis:
                print("假设不能为空，已跳过。")
                continue
        except (EOFError, KeyboardInterrupt):
            print()
            break
        prediction = pipeline.predict(premise, hypothesis)
        if as_json:
            print(json.dumps(prediction_to_json(prediction, pipeline.labels), ensure_ascii=False))
        else:
            print_prediction(
                prediction,
                pipeline.labels,
                pipeline.zh_labels,
                show_tokens=show_tokens,
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "从零实现的 PyTorch Transformer + 中文 NLI 预训练权重："
            "判断前提与假设是蕴含、中立还是矛盾。"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "不传参数时运行 6 条演示样例；传入 --premise 和 --hypothesis 运行单条推理；"
            "传入 --interactive 进入交互模式。"
        ),
    )
    parser.add_argument("--premise", "-p", help="前提文本")
    parser.add_argument("--hypothesis", "-H", help="假设文本")
    parser.add_argument("--demo", action="store_true", help="运行内置演示样例（默认行为）")
    parser.add_argument("--interactive", "-i", action="store_true", help="交互式逐条输入")
    parser.add_argument(
        "--model-dir",
        default=str(DEFAULT_MODEL_DIR),
        help=f"包含 config.json、vocab.txt、pytorch_model.bin 的目录（默认: {DEFAULT_MODEL_DIR}）",
    )
    parser.add_argument("--checkpoint", default=None, help="可选：自定义 pytorch_model.bin 路径")
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto", help="推理设备（默认: auto）"
    )
    parser.add_argument(
        "--max-length", type=int, default=512, help="最大词元数（上限为模型的位置编码长度 512）"
    )
    parser.add_argument("--batch-size", type=int, default=8, help="批量推理大小（默认: 8）")
    parser.add_argument("--show-tokens", action="store_true", help="显示分词后的 WordPiece 词元")
    parser.add_argument("--json", action="store_true", help="输出机器可读的 JSON")
    parser.add_argument(
        "--quiet", action="store_true", help="不打印模型加载信息（配合 --json 时自动启用）"
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    has_premise = args.premise is not None
    has_hypothesis = args.hypothesis is not None
    if has_premise != has_hypothesis:
        parser.error("--premise 和 --hypothesis 必须同时提供")
    single_pair = has_premise and has_hypothesis
    if args.interactive and single_pair:
        parser.error("--interactive 不能与 --premise/--hypothesis 同时使用")
    if args.demo and single_pair:
        parser.error("--demo 不能与 --premise/--hypothesis 同时使用")
    if single_pair and (not args.premise.strip() or not args.hypothesis.strip()):
        parser.error("前提和假设都不能为空")

    try:
        pipeline = NLIPipeline(
            args.model_dir,
            checkpoint=args.checkpoint,
            device=args.device,
            max_length=args.max_length,
            batch_size=args.batch_size,
            verbose=False,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"模型加载失败: {exc}", file=sys.stderr)
        return 2

    quiet = args.quiet or args.json
    if not quiet:
        print(f"模型: Erlangshen-Roberta-110M-NLI | 参数量: {pipeline.num_parameters:,}")
        print(
            f"权重: {pipeline.load_report.num_tensors_loaded} 个张量全部加载 | "
            f"设备: {pipeline.device} | 最大长度: {pipeline.max_length}"
        )
        print("标签: " + " / ".join(pipeline.zh_labels) + " (CONTRADICTION / NEUTRAL / ENTAILMENT)")

    if args.interactive:
        run_interactive(pipeline, args.show_tokens, args.json)
        return 0

    if single_pair:
        prediction = pipeline.predict(args.premise, args.hypothesis)
        if args.json:
            print(json.dumps(prediction_to_json(prediction, pipeline.labels), ensure_ascii=False, indent=2))
        else:
            print()
            print_prediction(
                prediction,
                pipeline.labels,
                pipeline.zh_labels,
                show_tokens=args.show_tokens,
            )
        return 0

    # Default mode: run the built-in demo examples.
    pairs = [(premise, hypothesis) for premise, hypothesis, _ in DEMOS]
    predictions = pipeline.predict_batch(pairs)
    if args.json:
        print(
            json.dumps(
                [prediction_to_json(prediction, pipeline.labels) for prediction in predictions],
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    print("\n演示样例（共 6 条，参考标签仅用于结果抽查）")
    correct = 0
    for i, ((premise, hypothesis, expected), prediction) in enumerate(
        zip(DEMOS, predictions), start=1
    ):
        print()
        print_prediction(
            prediction,
            pipeline.labels,
            pipeline.zh_labels,
            index=i,
            reference_label=expected,
            show_tokens=args.show_tokens,
        )
        correct += int(prediction.label == expected)
    print(f"\n演示抽查: {correct}/{len(DEMOS)} 与人工参考标签一致。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
