#!/usr/bin/env python
"""Download the Chinese NLI checkpoint used by this project.

Only ``huggingface_hub`` is needed for the download; the model and tokenizer
themselves do not import anything from Hugging Face's Transformers library.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parent
DEFAULT_REPO = "IDEA-CCNL/Erlangshen-Roberta-110M-NLI"
DEFAULT_DIR = ROOT / "pretrained" / "Erlangshen-Roberta-110M-NLI"
FILES = ("config.json", "vocab.txt", "pytorch_model.bin", "README.md")


def download(repo: str, output_dir: Path, files: Iterable[str], force: bool = False) -> None:
    # Use the standard HTTP downloader. Xet can require an extra writable cache
    # and is not needed for this single ~409 MB checkpoint.
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise SystemExit(
            "缺少 huggingface_hub。请先运行: python -m pip install huggingface_hub"
        ) from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    for filename in files:
        print(f"下载 {filename} ...", flush=True)
        path = hf_hub_download(
            repo_id=repo,
            filename=filename,
            local_dir=str(output_dir),
            force_download=force,
        )
        print(f"  -> {path}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="下载 IDEA-CCNL/Erlangshen-Roberta-110M-NLI 检查点")
    parser.add_argument("--repo", default=DEFAULT_REPO, help="Hugging Face 模型仓库")
    parser.add_argument("--output-dir", default=str(DEFAULT_DIR), help="保存目录")
    parser.add_argument("--force", action="store_true", help="即使本地已有文件也重新下载")
    parser.add_argument(
        "--endpoint",
        default=None,
        help="可选：Hugging Face 镜像地址，如 https://hf-mirror.com（须在导入 huggingface_hub 前设置）",
    )
    args = parser.parse_args()
    if args.endpoint:
        os.environ["HF_ENDPOINT"] = args.endpoint
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

    output_dir = Path(args.output_dir).expanduser().resolve()
    try:
        download(args.repo, output_dir, FILES, force=args.force)
    except Exception as exc:  # network/API errors: show a concise, actionable message
        print(f"下载失败: {type(exc).__name__}: {exc}")
        print("可尝试指定镜像，例如: python download_checkpoint.py --endpoint https://hf-mirror.com")
        return 1
    print(f"完成，模型目录: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
