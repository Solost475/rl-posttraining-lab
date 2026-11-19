import argparse
from dataclasses import replace
from pathlib import Path

from eval.sampling import evaluate_sampling_validation, load_sampling_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run multi-sample temperature evaluation (Pass@k & group variance) on frozen GSM8K validation."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "eval_gsm8k_sampling.yaml",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Use a provisional validation prefix for quick sanity checks.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        help="Override number of validation prompts per generation batch.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "evaluation",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Completed checkpoint.json or its directory; never overwrites Initial.",
    )
    parser.add_argument(
        "--no-track",
        action="store_true",
        help="Disable Forge upload for local diagnostic runs.",
    )
    args = parser.parse_args()
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("--batch-size must be a positive integer")
    config = load_sampling_config(args.config.expanduser().resolve())
    config = replace(
        config,
        batch_size=args.batch_size
        if args.batch_size is not None
        else config.batch_size,
        checkpoint_manifest=args.checkpoint.expanduser().resolve()
        if args.checkpoint
        else config.checkpoint_manifest,
        tracking_config=None if args.no_track else config.tracking_config,
    )
    evaluate_sampling_validation(
        config, args.output_dir.expanduser().resolve(), limit=args.limit
    )


if __name__ == "__main__":
    main()
