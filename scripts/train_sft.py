import argparse
import json
from dataclasses import replace
from pathlib import Path

from algos.sft_training import load_sft_config, run_sft

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train SFT from the shared local Initial."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "sft_gsm8k_seed42.yaml",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "sft"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Prepare/audit data on CPU; no model, Forge or updates.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Use a provisional prefix of the frozen training split.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        help="Override epochs, e.g. for a small-set overfit check.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        help="Stop after this many real optimizer steps; marks the run provisional.",
    )
    parser.add_argument(
        "--no-track", action="store_true", help="Disable Forge logging."
    )
    args = parser.parse_args()
    config = load_sft_config(args.config)
    if args.no_track:
        config = replace(config, tracking_config=None)
    if args.epochs is not None:
        config = replace(config, epochs=args.epochs)
    try:
        result = run_sft(
            config,
            args.output_dir.expanduser().resolve(),
            dry_run=args.dry_run,
            limit=args.limit,
            max_steps=args.max_steps,
        )
        if (
            not args.dry_run
            and config.monitoring.final_evaluation
            and not result.get("provisional", False)
        ):
            import torch

            from eval.gsm8k import evaluate_validation, load_evaluation_config

            # run_sft 已释放训练局部变量；清掉未占用缓存，避免污染评测显存峰值。
            torch.cuda.empty_cache()
            evaluation = replace(
                load_evaluation_config(config.evaluation_config),
                tracking_config=config.tracking_config,
                checkpoint_manifest=Path(result["run_directory"])
                / result["final_checkpoint"]
                / "checkpoint.json",
                compute_validation_loss=True,
            )
            try:
                evaluated = evaluate_validation(
                    evaluation, args.output_dir.expanduser().resolve() / "evaluation"
                )
            except BaseException as error:
                with (Path(result["run_directory"]) / "evaluation_receipt.json").open(
                    "x", encoding="utf-8"
                ) as stream:
                    json.dump(
                        {
                            "status": "training_completed_evaluation_failed",
                            "error_type": type(error).__name__,
                            "checkpoint": str(evaluation.checkpoint_manifest),
                        },
                        stream,
                        indent=2,
                    )
                raise
            with (Path(result["run_directory"]) / "evaluation_receipt.json").open(
                "x", encoding="utf-8"
            ) as stream:
                json.dump(
                    {
                        "status": "completed",
                        "checkpoint": str(evaluation.checkpoint_manifest),
                        "evaluation_directory": evaluated["run_directory"],
                        "evaluation_run_id": evaluated.get("forge_run_id"),
                        "evaluation_url": evaluated.get("forge_run_url"),
                        "greedy_accuracy": evaluated["greedy_accuracy"],
                        "validation_loss": evaluated["validation_loss"],
                    },
                    stream,
                    indent=2,
                )
            if config.tracking_config is not None and result.get("forge_run_id"):
                from monitor.forge import assert_private_project, load_forge_config

                tracking = load_forge_config(config.tracking_config)
                remote = assert_private_project(tracking).run(
                    f"{tracking.entity}/{tracking.project}/{result['forge_run_id']}"
                )
                remote.summary.update(
                    {
                        "final_eval/accuracy": evaluated["greedy_accuracy"],
                        "final_eval/loss": evaluated["validation_loss"]["loss"],
                        "final_eval/url": evaluated.get("forge_run_url"),
                    }
                )
    except NotImplementedError as error:
        parser.error(
            f"{error}；先完成 src/algos/sft.py，再运行核心测试。--dry-run 不要求核心实现。"
        )


if __name__ == "__main__":
    main()
