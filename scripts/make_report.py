import argparse
import csv
import json
from pathlib import Path
from typing import Any

import yaml

from monitor.experiments import (
    comparable_evaluations,
    export_registry_summary,
    load_evaluation_record,
    sha256_file,
)
from monitor.plots import (
    compute_difficulty_breakdown,
    generate_report_plots,
    load_difficulty_map,
    sort_registered_runs,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_initial_sampling_context(
    report_root: Path,
) -> tuple[dict[str, Any] | None, dict[str, str] | None]:
    """加载已登记的非临时 Initial 采样评测及冻结难度分层映射，并核对 SHA-256。"""
    sampling_dir = report_root / "sampling_runs"
    if not sampling_dir.exists():
        return None, None
    candidates: list[dict[str, Any]] = []
    for path in sorted(sampling_dir.glob("*.yaml")):
        entry = yaml.safe_load(path.read_text(encoding="utf-8"))
        if (
            entry.get("algorithm") == "Initial"
            and entry.get("evaluation_scope") == "validation_sampling"
            and not entry.get("provisional", False)
        ):
            candidates.append(entry)
    if not candidates:
        return None, None
    entry = candidates[-1]
    source = entry.get("source", {})
    diff_rel = source.get("difficulty_groups")
    if not diff_rel:
        return entry, None
    diff_path = PROJECT_ROOT / diff_rel
    if not diff_path.exists():
        return entry, None
    expected_sha = source.get("difficulty_groups_sha256")
    if expected_sha and sha256_file(diff_path) != expected_sha:
        raise ValueError(f"Immutable difficulty_groups changed for {entry['id']}")
    return entry, load_difficulty_map(diff_path)


def _find_dpo_metrics_jsonl(
    entries: list[tuple[dict[str, Any], Any]],
) -> Path | None:
    """按已登记 DPO 评测的 source_training_run_id 精确定位对应训练 metrics.jsonl。"""
    return _find_training_metrics_jsonl(entries, algorithm="DPO", subdir="dpo")


def _find_training_metrics_jsonl(
    entries: list[tuple[dict[str, Any], Any]],
    *,
    algorithm: str,
    subdir: str,
) -> Path | None:
    """按已登记评测的 source_training_run_id（或最新已完成训练）定位 metrics.jsonl。"""
    run_ids = [
        record.summary.get("source_training_run_id")
        for entry, record in entries
        if entry.get("algorithm") == algorithm
        and not record.summary.get("provisional", False)
        and record.summary.get("source_training_run_id")
    ]
    algo_root = PROJECT_ROOT / "outputs" / subdir
    if not algo_root.exists():
        return None
    if run_ids:
        target_id = str(run_ids[-1])
        for training_json in sorted(algo_root.glob("*/training.json")):
            payload = json.loads(training_json.read_text(encoding="utf-8"))
            if (
                payload.get("forge_run_id") == target_id
                and payload.get("status") == "completed"
            ):
                metrics = training_json.parent / "metrics.jsonl"
                if metrics.exists():
                    return metrics
    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build an auditable overview and PNG plots from registered experiment records."
    )
    parser.add_argument("--report-root", type=Path, default=PROJECT_ROOT / "reports")
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "reports"
    )
    parser.add_argument(
        "--plots-dir", type=Path, default=PROJECT_ROOT / "outputs" / "plots"
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating PNG plots under --plots-dir.",
    )
    parser.add_argument(
        "--reference-id",
        help="Explicit Initial reference when several baselines are registered.",
    )
    parser.add_argument(
        "--registry-only",
        action="store_true",
        help="Export recorded YAML scores without local run files.",
    )
    args = parser.parse_args()
    if args.registry_only and args.reference_id:
        parser.error("--reference-id requires local per-question records")
    if not args.reference_id and export_registry_summary(
        args.report_root,
        PROJECT_ROOT,
        args.output_dir,
        final=False,
        registry_only=args.registry_only,
    ):
        return
    entries = []
    for path in sorted((args.report_root / "runs").glob("*.yaml")):
        entry = yaml.safe_load(path.read_text(encoding="utf-8"))
        source = entry["source"]
        record = load_evaluation_record(PROJECT_ROOT / source["summary"])
        if (
            record.source_sha256 != source["summary_sha256"]
            or record.samples_sha256 != source["samples_sha256"]
        ):
            raise ValueError(f"Immutable source data changed for {entry['id']}")
        entries.append((entry, record))
    if not entries:
        parser.error("No registered experiments; import a completed evaluation first")
    entries = sort_registered_runs(entries)
    references = [
        (entry, record)
        for entry, record in entries
        if entry["algorithm"] == "Initial"
        and record.summary["mode"] == "validation"
        and not record.summary["provisional"]
    ]
    if args.reference_id:
        references = [item for item in references if item[0]["id"] == args.reference_id]
        if not references:
            parser.error("Requested Initial reference does not exist")
    if len(references) > 1:
        parser.error(
            "Several Initial baselines exist; select --reference-id explicitly"
        )
    reference = references[0] if references else None
    sampling_entry, difficulty_map = _load_initial_sampling_context(args.report_root)

    overview = []
    for entry, record in entries:
        comparison = None
        if reference is not None and entry["id"] != reference[0]["id"]:
            comparison = comparable_evaluations(reference[1], record)
        difficulty_breakdown = (
            compute_difficulty_breakdown(record, difficulty_map)
            if difficulty_map is not None
            else None
        )
        overview.append(
            {
                "id": entry["id"],
                "stage": entry["stage"],
                "algorithm": entry["algorithm"],
                "evaluation_seed": entry["evaluation_seed"],
                "training_seed": entry["training_seed"],
                "evaluation_scope": record.summary["mode"],
                "provisional": record.summary["provisional"],
                "examples": record.statistics["examples"],
                "accuracy_pct": 100 * record.statistics["greedy_accuracy"],
                "easy_pct": (
                    difficulty_breakdown["easy"]["accuracy_pct"]
                    if difficulty_breakdown
                    else None
                ),
                "medium_pct": (
                    difficulty_breakdown["medium"]["accuracy_pct"]
                    if difficulty_breakdown
                    else None
                ),
                "hard_pct": (
                    difficulty_breakdown["hard"]["accuracy_pct"]
                    if difficulty_breakdown
                    else None
                ),
                "validation_loss": record.summary.get("validation_loss", {}).get(
                    "loss"
                ),
                "validation_perplexity": record.summary.get("validation_loss", {}).get(
                    "perplexity"
                ),
                "validation_token_accuracy": record.summary.get(
                    "validation_loss", {}
                ).get("mean_token_accuracy"),
                "source_training_run_id": record.summary.get("source_training_run_id"),
                "delta_vs_initial_pp": comparison["accuracy_delta_pp"]
                if comparison
                else None,
                "comparison": comparison,
                "difficulty_breakdown": difficulty_breakdown,
                "generated_tokens": record.statistics["length"]["total"],
                "generation_seconds": record.statistics["generation_seconds"],
                "elapsed_seconds": record.statistics["elapsed_seconds"],
                "mean_response_tokens": record.statistics["length"]["mean"],
                "p95_response_tokens": record.statistics["length"]["p95"],
                "forge_url": entry["forge_url"],
                "notes": entry["notes"],
            }
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "experiments.json").write_text(
        json.dumps(overview, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    columns = [
        "id",
        "stage",
        "algorithm",
        "evaluation_seed",
        "training_seed",
        "evaluation_scope",
        "provisional",
        "examples",
        "accuracy_pct",
        "delta_vs_initial_pp",
        "easy_pct",
        "medium_pct",
        "hard_pct",
        "validation_loss",
        "validation_perplexity",
        "validation_token_accuracy",
        "source_training_run_id",
        "generated_tokens",
        "generation_seconds",
        "elapsed_seconds",
        "mean_response_tokens",
        "p95_response_tokens",
        "forge_url",
    ]
    with (args.output_dir / "experiments.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(overview)

    generated_plots: dict[str, Path] = {}
    if not args.no_plots:
        dpo_metrics = _find_dpo_metrics_jsonl(entries)
        grpo_metrics = _find_training_metrics_jsonl(
            entries, algorithm="GRPO", subdir="grpo"
        )
        ppo_metrics = _find_training_metrics_jsonl(
            entries, algorithm="PPO", subdir="ppo"
        )
        dapo_metrics = _find_training_metrics_jsonl(
            entries, algorithm="DAPO", subdir="dapo"
        )
        generated_plots = generate_report_plots(
            entries,
            args.plots_dir,
            sampling_entry=sampling_entry,
            difficulty_map=difficulty_map,
            dpo_metrics_jsonl=dpo_metrics,
            grpo_metrics_jsonl=grpo_metrics,
            ppo_metrics_jsonl=ppo_metrics,
            dapo_metrics_jsonl=dapo_metrics,
        )

    print(f"Recorded experiments: {len(overview)}")
    print("Overview:", args.output_dir / "experiments.csv")
    if generated_plots:
        print(f"Generated plots ({len(generated_plots)}):")
        for name, path in generated_plots.items():
            print(f"  - {name}: {path}")
    print(
        "Undefined improvements are blank, not zero; protocol mismatches are not compared."
    )


if __name__ == "__main__":
    main()
