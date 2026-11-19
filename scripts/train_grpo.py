import argparse
import json
from dataclasses import replace
from pathlib import Path

from algos.grpo_training import load_grpo_config, run_grpo

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train online GRPO / RLOO from the shared Initial checkpoint."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "grpo_gsm8k_seed42.yaml",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "grpo",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config, data split, and GRPO core without loading GPU weights.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Use a provisional prefix of the frozen training split (e.g. 16-question overfit check).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        help="Stop after this many rollout steps; marks the run provisional.",
    )
    parser.add_argument(
        "--no-track",
        action="store_true",
        help="Disable live Forge logging for local checks.",
    )
    args = parser.parse_args()
    config = load_grpo_config(args.config)
    if args.no_track:
        config = replace(config, tracking_config=None)

    result = run_grpo(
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
        and result.get("final_checkpoint")
    ):
        import torch

        from eval.gsm8k import evaluate_validation, load_evaluation_config

        if torch.cuda.is_available():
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


if __name__ == "__main__":
    main()
