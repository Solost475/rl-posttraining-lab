import argparse
from pathlib import Path

import yaml

from monitor.review_translation import localize_review

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Add local Chinese auxiliary translations; preserve English and CSV annotations."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "review_translation.yaml",
    )
    args = parser.parse_args()
    path = args.config.expanduser().resolve()
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    localize_review(
        (path.parent / config["review_directory"]).resolve(),
        (path.parent / config["model_manifest"]).resolve(),
        batch_size=config["batch_size"],
        num_beams=config["num_beams"],
        max_new_tokens=config["max_new_tokens"],
        max_chars=config["source_chunk_characters"],
    )


if __name__ == "__main__":
    main()
