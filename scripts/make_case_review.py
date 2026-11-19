import argparse
from pathlib import Path

from monitor.case_review import export_review, load_review_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a readonly paired case viewer and blank review CSVs."
    )
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "configs" / "case_review.yaml"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "case_review"
    )
    args = parser.parse_args()
    directory = export_review(
        load_review_config(args.config), args.output_dir.expanduser().resolve()
    )
    print("Paired review:", directory / "review.html")
    print("Blank pilot worksheet:", directory / "review_sample.csv")
    print("Changed pairs:", directory / "changed_pairs.csv")
    print("All pairs:", directory / "all_pairs.csv")
    print("Selection and immutable sources:", directory / "manifest.json")


if __name__ == "__main__":
    main()
