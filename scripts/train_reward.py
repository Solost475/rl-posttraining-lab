"""E7：在已有的训练采样池上用 TRL 训练成对奖励模型。"""

import argparse
from pathlib import Path

from algos.reward_model import train_reward

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/reward_gsm8k_seed42.yaml"
    )
    parser.add_argument("--variant", choices=["mixed", "numeric"], required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/e7")
    parser.add_argument("--pool-summary", type=Path)
    parser.add_argument(
        "--max-steps", type=int, help="Provisional optimizer step limit"
    )
    parser.add_argument("--no-track", action="store_true")
    args = parser.parse_args()
    train_reward(
        args.config.resolve(),
        args.output_dir.resolve(),
        variant=args.variant,
        pool_summary=args.pool_summary,
        max_steps=args.max_steps,
        track=not args.no_track,
    )


if __name__ == "__main__":
    main()
