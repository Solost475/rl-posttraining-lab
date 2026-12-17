"""用 E7 两组标量奖励模型和 DPO 对同一批已有候选做离线排序。"""

import argparse
from pathlib import Path

from eval.reward_scoring import rerank

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/rerank_gsm8k_seed42.yaml"
    )
    parser.add_argument("--mixed-run", type=Path, required=True)
    parser.add_argument("--numeric-run", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/e7")
    parser.add_argument("--no-track", action="store_true")
    args = parser.parse_args()
    rerank(
        args.config.resolve(),
        args.output_dir.resolve(),
        {"mixed": args.mixed_run.resolve(), "numeric": args.numeric_run.resolve()},
        track=not args.no_track,
    )


if __name__ == "__main__":
    main()
