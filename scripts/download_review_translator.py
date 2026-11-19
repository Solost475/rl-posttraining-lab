"""下载固定的英中翻译器；不下载执行仓库代码，不上传实验文本。"""

import argparse
import json
import os
from pathlib import Path
from tempfile import mkdtemp

# 某些网络无法访问 Xet 的数据通道，使用 HF 官方 HTTP 下载路径。
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")

from huggingface_hub import snapshot_download

from monitor.experiments import sha256_file

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "Helsinki-NLP/opus-mt-en-zh"
REVISION = "408d9bc410a388e1d9aef112a2daba955b945255"
FILES = [
    "config.json",
    "generation_config.json",
    "pytorch_model.bin",
    "source.spm",
    "target.spm",
    "tokenizer_config.json",
    "vocab.json",
    "README.md",
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download the pinned local review translator with normal HTTP transport."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "case_review" / "review_translator.json",
    )
    parser.add_argument(
        "--resume-dir",
        type=Path,
        help="Resume this downloader's isolated model directory.",
    )
    args = parser.parse_args()
    path = args.manifest.expanduser().resolve()
    if path.exists():
        raise FileExistsError(
            "Translator manifest already exists; reuse it instead of overwriting"
        )
    cache = Path.home() / ".cache" / "rl-posttraining-lab"
    cache.mkdir(parents=True, exist_ok=True)
    directory = (
        args.resume_dir.expanduser().resolve()
        if args.resume_dir
        else Path(mkdtemp(prefix="review-en-zh-", dir=cache))
    )
    if not directory.is_relative_to(cache.resolve()):
        raise ValueError("Model data must stay in its isolated project cache")
    snapshot_download(
        repo_id=MODEL_ID,
        revision=REVISION,
        local_dir=directory,
        allow_patterns=FILES,
        max_workers=1,
    )
    missing = [name for name in FILES if not (directory / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing translation model files: {missing}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(
            {
                "model_id": MODEL_ID,
                "revision": REVISION,
                "local_path": str(directory),
                "purpose": "auxiliary_review_translation_only",
                "license": "Apache-2.0",
                "target_prefix": ">>cmn_Hans<< ",
                "files_sha256": {name: sha256_file(directory / name) for name in FILES},
            },
            stream,
            indent=2,
        )
    print("Local translator manifest:", path, flush=True)


if __name__ == "__main__":
    main()
