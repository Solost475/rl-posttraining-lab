"""E9：固定 GRPO 末轮权重，采集同一题的正例、采样错解和贪心错解。"""

import argparse
import json
from pathlib import Path

from rollout.recovery import build_recovery_pool

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/recovery_gsm8k_seed42.yaml"
    )
    parser.add_argument("--part", choices=("pilot", "remainder"), default="pilot")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/e9")
    parser.add_argument(
        "--dry-run", action="store_true", help="核验权重指纹和训练题范围"
    )
    parser.add_argument("--no-track", action="store_true")
    args = parser.parse_args()
    summary = build_recovery_pool(
        args.config.resolve(),
        args.output_dir.resolve(),
        part=args.part,
        dry_run=args.dry_run,
        track=not args.no_track,
    )
    print(
        json.dumps({k: v for k, v in summary.items() if k != "question_ids"}, indent=2)
    )


if __name__ == "__main__":
    main()
