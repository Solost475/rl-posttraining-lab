import argparse
import json
from pathlib import Path
from tempfile import mkdtemp

from huggingface_hub import HfApi, snapshot_download

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOWNLOAD_PATTERNS = ["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"]
REQUIRED_FILES = (
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
)


def download_initial(
    cache_root: Path, manifest_path: Path, revision: str | None = None
) -> dict[str, str]:
    if manifest_path.exists():
        raise FileExistsError(
            f"Initial manifest already exists; reuse the recorded checkpoint: {manifest_path}"
        )

    resolved_revision = HfApi().model_info(MODEL_ID, revision=revision).sha
    if not resolved_revision:
        raise RuntimeError("Hugging Face did not return a model commit revision.")

    cache_root.mkdir(parents=True, exist_ok=True)
    model_dir = Path(mkdtemp(prefix="qwen-initial-", dir=cache_root)).resolve()
    snapshot_download(
        repo_id=MODEL_ID,
        revision=resolved_revision,
        local_dir=model_dir,
        allow_patterns=DOWNLOAD_PATTERNS,
    )
    for filename in REQUIRED_FILES:
        if not (model_dir / filename).is_file():
            raise FileNotFoundError(f"Downloaded checkpoint is missing {filename}")

    manifest = {
        "model_id": MODEL_ID,
        "revision": resolved_revision,
        "local_path": str(model_dir),
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2)
        stream.write("\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download and record the shared Initial checkpoint without loading it."
    )
    parser.add_argument(
        "--cache-root",
        type=Path,
        default=Path.home() / ".cache" / "rl-posttraining-lab",
        help="Parent directory for a new, empty model download directory.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=PROJECT_ROOT / "data" / "initial_model.json",
        help="New local JSON manifest; an existing manifest will not be overwritten.",
    )
    parser.add_argument(
        "--revision",
        help="Optional model revision to resolve to an exact commit before downloading.",
    )
    args = parser.parse_args()
    manifest_path = args.manifest.expanduser().resolve()
    manifest = download_initial(
        args.cache_root.expanduser().resolve(), manifest_path, args.revision
    )
    print("Revision:", manifest["revision"])
    print("Model directory:", manifest["local_path"])
    print("Manifest:", manifest_path)


if __name__ == "__main__":
    main()
