import argparse
from dataclasses import replace
from pathlib import Path

from rollout.pool import build_rollout_pool, load_rollout_pool_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the shared offline GSM8K training rollout pool from Initial."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "rollout_pool_gsm8k_seed42.yaml",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "rollout_pool",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Use a provisional prefix of the training split for quick checks.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        help="Override number of training prompts per generation batch.",
    )
    parser.add_argument(
        "--resume-dir",
        type=Path,
        help="Resume an interrupted rollout pool directory without repeating finished questions.",
    )
    parser.add_argument(
        "--no-track",
        action="store_true",
        help="Disable live Forge logging.",
    )
    args = parser.parse_args()
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("--batch-size must be a positive integer")
    config = load_rollout_pool_config(args.config.expanduser().resolve())
    config = replace(
        config,
        batch_size=args.batch_size
        if args.batch_size is not None
        else config.batch_size,
        tracking_config=None if args.no_track else config.tracking_config,
    )
    build_rollout_pool(
        config,
        args.output_dir.expanduser().resolve(),
        limit=args.limit,
        resume_dir=args.resume_dir,
    )


if __name__ == "__main__":
    main()
