#!/usr/bin/env python
"""Download the OCNLI development split used by evaluate_ocnli.py.

The dataset is not committed to this repository. Only ``huggingface_hub`` is
needed for the download; inference itself does not depend on Hugging Face.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_REPO = "Fred666/ocnli"
DEFAULT_FILENAME = "ocnli_test_std.csv"
DEFAULT_OUTPUT = ROOT / "evaluation" / "ocnli" / DEFAULT_FILENAME


def main() -> int:
    parser = argparse.ArgumentParser(description="下载 OCNLI 开发集 CSV")
    parser.add_argument("--repo", default=DEFAULT_REPO, help="Hugging Face 数据集仓库")
    parser.add_argument("--filename", default=DEFAULT_FILENAME, help="仓库中的 CSV 文件名")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="保存路径")
    parser.add_argument("--force", action="store_true", help="即使本地已有文件也重新下载")
    parser.add_argument(
        "--endpoint",
        default=None,
        help="可选：Hugging Face 镜像地址，如 https://hf-mirror.com",
    )
    args = parser.parse_args()

    if args.endpoint:
        os.environ["HF_ENDPOINT"] = args.endpoint
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("缺少 huggingface_hub。请先运行: python -m pip install huggingface_hub")
        return 1

    output = Path(args.output).expanduser().resolve()
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        print(f"下载 {args.repo}/{args.filename} ...", flush=True)
        downloaded = Path(
            hf_hub_download(
                repo_id=args.repo,
                filename=args.filename,
                repo_type="dataset",
                local_dir=str(output.parent),
                force_download=args.force,
            )
        )
        if downloaded.resolve() != output:
            output.write_bytes(downloaded.read_bytes())
            downloaded.unlink()
    except Exception as exc:  # network/API errors: show a concise, actionable message
        print(f"下载失败: {type(exc).__name__}: {exc}")
        print("可尝试指定镜像，例如: python download_ocnli.py --endpoint https://hf-mirror.com")
        return 1

    print(f"完成，数据文件: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
