"""串行调用正式 CLI，复用同一个训练采样池，只评测验证集。"""

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path
from tempfile import mkdtemp

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run", action="store_true", help="Print the command plan only."
    )
    parser.add_argument(
        "--no-track", action="store_true", help="Use local output only."
    )
    parser.add_argument(
        "--pool-summary", type=Path, help="Reuse a completed shared pool."
    )
    args = parser.parse_args()

    # 隔离每次复现，防止误取并发任务或旧实验的采样池和 checkpoint。
    root = PROJECT_ROOT / "outputs" / "core"
    if args.dry_run:
        root = root / "RUN"
    else:
        root.mkdir(parents=True, exist_ok=True)
        root = Path(mkdtemp(dir=root, prefix="seed42-"))

    def run(script: str, output: str, *options: str | Path) -> None:
        command = [
            sys.executable,
            "-I",
            f"scripts/{script}.py",
            "--output-dir",
            str(root / output),
        ]
        command.extend(map(str, options))
        if args.no_track:
            command.append("--no-track")
        print(shlex.join(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, cwd=PROJECT_ROOT, check=True)

    run("evaluate", "initial")
    run("evaluate_sampling", "initial")
    run("train_sft", "sft")
    if args.pool_summary:
        pool = args.pool_summary.expanduser().resolve()
    else:
        run("build_rollout_pool", "pool")
        pool = root / "pool" / "POOL" / "pool_summary.json"
        if not args.dry_run:
            (pool,) = (root / "pool").glob("*/pool_summary.json")

    for method in ("rsft", "rsft_matched", "dpo"):
        script = "train_dpo" if method == "dpo" else "train_rsft"
        run(
            script,
            method,
            "--config",
            f"configs/{method}_gsm8k_seed42.yaml",
            "--pool-summary",
            pool,
        )

    run("train_grpo", "grpo")
    checkpoint = root / "grpo" / "RUN" / "FINAL_CHECKPOINT"
    if not args.dry_run:
        (training,) = (root / "grpo").glob("grpo-train-*/training.json")
        checkpoint = (
            training.parent
            / json.loads(training.read_text(encoding="utf-8"))["final_checkpoint"]
        )
    run("evaluate_sampling", "grpo/evaluation", "--checkpoint", checkpoint)
    for method in ("dr_grpo", "rloo", "dapo", "dapo_kl"):
        run("train_grpo", method, "--config", f"configs/{method}_gsm8k_seed42.yaml")
    run("train_ppo", "ppo")


if __name__ == "__main__":
    main()
