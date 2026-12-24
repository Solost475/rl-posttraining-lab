"""E10：从同一个 GRPO-925 分别训练正例、采样负例、贪心负例三组。"""

import argparse
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import torch
import yaml

from algos.dpo_training import DPOConfig, run_dpo
from algos.sft_training import SFTConfig, run_sft
from eval.gsm8k import evaluate_validation, load_evaluation_config
from monitor.sft_monitor import SFTMonitoringConfig
from rollout.checkpoints import RECOVERY_ALGORITHMS

ROOT = Path(__file__).resolve().parents[1]


def train_arm(path: Path, root: Path, arm: str, *, dry_run: bool, track: bool) -> None:
    raw = yaml.safe_load(path.read_text())
    dpo = raw.pop("dpo")
    for key in ("evaluation_config", "rollout_pool_summary"):
        raw[key] = (path.parent / raw[key]).resolve()
    raw["tracking_config"] = (
        (path.parent / raw["tracking_config"]).resolve()
        if track and raw.get("tracking_config")
        else None
    )
    raw["monitoring"] = SFTMonitoringConfig(**raw["monitoring"])
    algorithm = RECOVERY_ALGORITHMS[arm]
    output = root / arm
    if arm == "rsft":
        config = SFTConfig(path=path, algorithm=algorithm, **raw)
        result = run_sft(config, output, dry_run=dry_run)
    else:
        config = DPOConfig(path=path, algorithm=algorithm, **raw, **dpo)
        result = run_dpo(config, output, dry_run=dry_run)
    if dry_run or not config.monitoring.final_evaluation:
        return
    torch.cuda.empty_cache()
    # 同一 HF 协议，E10 单独登记，避免覆盖主线三基准的算法记录。
    directory = Path(result["run_directory"])
    evaluation = replace(
        load_evaluation_config(config.evaluation_config),
        tracking_config=config.tracking_config,
        checkpoint_manifest=directory / result["final_checkpoint"] / "checkpoint.json",
        report_root=ROOT / "reports" / "recovery",
        compute_validation_loss=True,
    )
    evaluated = evaluate_validation(evaluation, output / "evaluation")
    with (directory / "evaluation_receipt.json").open("x") as stream:
        json.dump(
            {
                "status": evaluated["status"],
                "checkpoint": str(evaluation.checkpoint_manifest),
                "evaluation_directory": evaluated["run_directory"],
                "evaluation_run_id": evaluated.get("forge_run_id"),
                "evaluation_url": evaluated.get("forge_run_url"),
                "greedy_accuracy": evaluated["greedy_accuracy"],
                "validation_loss": evaluated["validation_loss"]["loss"],
            },
            stream,
            indent=2,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs/recovery_training_gsm8k_seed42.yaml",
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/e10")
    parser.add_argument("--arm", choices=list(RECOVERY_ALGORITHMS))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-track", action="store_true")
    args = parser.parse_args()
    if args.arm:
        train_arm(
            args.config.resolve(),
            args.output_dir.resolve(),
            args.arm,
            dry_run=args.dry_run,
            track=not args.no_track,
        )
        return
    # 每组独立进程，释放 GPU 和跟踪器；单组失败时可用 --arm 仅重试该组。
    for arm in RECOVERY_ALGORITHMS:
        subprocess.run(
            [
                sys.executable,
                "-I",
                "-u",
                str(Path(__file__).resolve()),
                *sys.argv[1:],
                "--arm",
                arm,
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
