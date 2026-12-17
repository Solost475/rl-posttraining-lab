"""E6 封存最终测试集统一评测 CLI（必须显式传 ``--final`` 授权）。"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from eval.final_test import (
    discover_registered_targets,
    evaluate_final_benchmark,
    final_registry_path,
    load_final_eval_config,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run sealed E6 final blind evaluation (GSM8K test / MATH-500)."
    )
    parser.add_argument(
        "--final",
        action="store_true",
        help="Explicit authorization required to unseal and run final test sets.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Final eval YAML (e.g. configs/eval_gsm8k_final.yaml or eval_math500_final.yaml).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "final_eval",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Single checkpoint.json to evaluate; omit for Initial unless --all-registered is set.",
    )
    parser.add_argument(
        "--display-label",
        type=str,
        help="Optional distinct display/registry label for single-checkpoint eval (e.g. 'DAPO v2').",
    )
    parser.add_argument(
        "--source-validation-run-id",
        type=str,
        help="Optional Val-500 registry ID linked to this single checkpoint.",
    )
    parser.add_argument(
        "--all-registered",
        action="store_true",
        help="Evaluate all non-provisional models registered in reports/runs/*.yaml in order.",
    )
    parser.add_argument(
        "--algorithms",
        nargs="+",
        help="Optional subset of algorithm names when using --all-registered.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip algorithms already recorded under reports/final_runs/<benchmark>/.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        help="Override left-padded greedy generation batch_size.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Run a provisional prefix (disables registry write and Forge upload).",
    )
    parser.add_argument(
        "--no-track",
        action="store_true",
        help="Skip Forge upload during GPU execution (can sync afterward via make_final_report.py).",
    )
    args = parser.parse_args()
    if not args.final:
        parser.error("Final test sets are sealed; pass --final explicitly to run.")
    if args.all_registered and args.checkpoint is not None:
        parser.error("Cannot combine --all-registered and --checkpoint")

    config = load_final_eval_config(args.config)
    if args.batch_size is not None:
        config = replace(config, batch_size=args.batch_size)
    out_dir = args.output_dir.expanduser().resolve()

    if args.all_registered:
        report_root = config.report_root or (PROJECT_ROOT / "reports")
        targets = discover_registered_targets(report_root, PROJECT_ROOT)
        if args.algorithms:
            allowed = set(args.algorithms)
            targets = [t for t in targets if t.algorithm in allowed]
            if not targets:
                parser.error(f"No registered algorithms match: {args.algorithms}")
        results: list[dict[str, object]] = []
        for idx, target in enumerate(targets, start=1):
            reg = final_registry_path(report_root, config.benchmark, target.algorithm)
            if args.skip_existing and args.limit is None and reg.exists():
                print(
                    f"[{idx}/{len(targets)}] SKIP {config.benchmark} / {target.algorithm} "
                    f"(already registered at {reg.name})",
                    flush=True,
                )
                continue
            print(
                f"[{idx}/{len(targets)}] START {config.benchmark} / {target.algorithm} "
                f"(batch_size={config.batch_size}, max_new_tokens={config.max_new_tokens})",
                flush=True,
            )
            summary = evaluate_final_benchmark(
                config,
                out_dir,
                allow_final=args.final,
                checkpoint_manifest=target.checkpoint_manifest,
                source_validation_run_id=target.source_val_run_id,
                limit=args.limit,
                track=not args.no_track,
                project_root=PROJECT_ROOT,
            )
            acc = 100.0 * float(summary["greedy_accuracy"])
            oc = summary["outcome_counts"]
            print(
                f"[{idx}/{len(targets)}] DONE  {config.benchmark} / {target.algorithm}: "
                f"{oc['correct']}/{summary['completed_examples']} = {acc:.2f}% "
                f"(fmt_fail={oc['format_failure']}, parse_fail={oc['parse_failure']}, "
                f"trunc={oc['truncated']}, mean_len={summary['mean_generated_tokens']:.1f}, "
                f"gen_s={summary['generation_seconds_total']:.1f}s)",
                flush=True,
            )
            results.append(
                {
                    "algorithm": target.algorithm,
                    "accuracy_pct": round(acc, 4),
                    "correct": oc["correct"],
                    "examples": summary["completed_examples"],
                    "truncated": oc["truncated"],
                    "format_failure": oc["format_failure"],
                    "parse_failure": oc["parse_failure"],
                    "mean_tokens": round(float(summary["mean_generated_tokens"]), 2),
                    "generation_seconds": round(
                        float(summary["generation_seconds_total"]), 2
                    ),
                    "summary_path": summary["summary_path"],
                }
            )
        print(json.dumps({"benchmark": config.benchmark, "runs": results}, indent=2))
        return

    summary = evaluate_final_benchmark(
        config,
        out_dir,
        allow_final=args.final,
        checkpoint_manifest=args.checkpoint.expanduser().resolve()
        if args.checkpoint
        else None,
        source_validation_run_id=args.source_validation_run_id,
        display_label=args.display_label,
        limit=args.limit,
        track=not args.no_track,
        project_root=PROJECT_ROOT,
    )
    print(
        json.dumps(
            {
                "benchmark": summary["benchmark"],
                "algorithm": summary["algorithm"],
                "examples": summary["completed_examples"],
                "greedy_accuracy": summary["greedy_accuracy"],
                "outcome_counts": summary["outcome_counts"],
                "mean_generated_tokens": summary["mean_generated_tokens"],
                "generation_seconds_total": summary["generation_seconds_total"],
                "summary_path": summary["summary_path"],
                "registry_path": summary.get("registry_path"),
                "forge_run_url": summary.get("forge_run_url"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
