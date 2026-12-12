import argparse
from dataclasses import replace
from pathlib import Path

from eval.gsm8k import evaluate_validation, load_evaluation_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate only the frozen GSM8K validation split."
    )
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "configs" / "eval_gsm8k.yaml"
    )
    parser.add_argument(
        "--limit", type=int, help="Use a provisional validation prefix."
    )
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "evaluation"
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Completed checkpoint.json or its directory; never overwrites Initial.",
    )
    parser.add_argument(
        "--validation-loss",
        action="store_true",
        help="Also compute teacher-forced loss/token metrics on exactly this validation membership.",
    )
    parser.add_argument(
        "--no-track", action="store_true", help="Disable Forge logging."
    )
    args = parser.parse_args()
    config = load_evaluation_config(args.config.expanduser().resolve())
    config = replace(
        config,
        tracking_config=None if args.no_track else config.tracking_config,
        checkpoint_manifest=args.checkpoint.expanduser().resolve()
        if args.checkpoint
        else config.checkpoint_manifest,
        compute_validation_loss=args.validation_loss or config.compute_validation_loss,
    )
    evaluate_validation(
        config, args.output_dir.expanduser().resolve(), limit=args.limit
    )


if __name__ == "__main__":
    main()
