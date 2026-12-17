import csv
import hashlib
import json
import math
import os
import statistics
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

OUTCOMES = ("correct", "incorrect", "format_failure", "parse_failure", "truncated")


def export_registry_summary(
    report_root: Path,
    project_root: Path,
    output_dir: Path,
    *,
    final: bool,
    registry_only: bool,
) -> bool:
    """干净检出可读历史汇总。有任何原始文件时默认走完整校验，避免掩盖损坏。"""
    patterns = (
        ("final_runs/*/*.yaml",) if final else ("runs/*.yaml", "sampling_runs/*.yaml")
    )
    rows = []
    for pattern in patterns:
        for path in sorted(report_root.glob(pattern)):
            entry = yaml.safe_load(path.read_text(encoding="utf-8"))
            source = entry["source"]
            if not registry_only and any(
                (project_root / source[key]).exists()
                for key in ("summary", "samples", "groups")
                if key in source
            ):
                return False
            stats = entry.get("statistics", {})
            sampling = entry.get("sampling_metrics", {})
            examples = (stats or sampling)["examples"]
            accuracy = stats.get("greedy_accuracy")
            if stats and not math.isclose(stats["correct"] / examples, accuracy):
                raise ValueError(f"Registered accuracy does not match counts: {path}")
            rows.append(
                {
                    "id": entry["id"],
                    "algorithm": entry.get("display_label") or entry["algorithm"],
                    "benchmark": entry.get("benchmark", "gsm8k_validation"),
                    "scope": entry.get("evaluation_scope", "validation"),
                    "provisional": entry.get("provisional", False),
                    "training_seed": entry.get("training_seed"),
                    "evaluation_seed": entry["evaluation_seed"],
                    "examples": examples,
                    "correct": stats.get("correct"),
                    "greedy_accuracy": accuracy,
                    **{
                        f"pass_at_{k}": sampling.get("pass_at_k", {}).get(str(k))
                        for k in (1, 2, 4, 8)
                    },
                    "summary_sha256": source["summary_sha256"],
                }
            )
    if not rows:
        raise ValueError(f"No registered evaluations under {report_root}")

    # 单独命名，防止覆盖基于逐题原始文件的配对统计和图表。
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / ("final_registry.csv" if final else "validation_registry.csv")
    with output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"YAML registry only ({len(rows)} runs, source files unverified): {output}")
    return True


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def percentile(values: list[int | float], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def wilson_interval(correct: int, total: int) -> list[float] | None:
    if total == 0:
        return None
    z = 1.959963984540054
    proportion = correct / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    half = (
        z
        * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total**2))
        / denominator
    )
    return [center - half, center + half]


def _length_statistics(lengths: list[int]) -> dict[str, float | int | None]:
    return {
        "count": len(lengths),
        "total": sum(lengths),
        "mean": statistics.mean(lengths) if lengths else None,
        "median": statistics.median(lengths) if lengths else None,
        "p90": percentile(lengths, 0.9),
        "p95": percentile(lengths, 0.95),
        "min": min(lengths) if lengths else None,
        "max": max(lengths) if lengths else None,
    }


@dataclass
class EvaluationRecord:
    summary_path: Path
    samples_path: Path
    summary: dict[str, Any]
    samples: list[dict[str, Any]]
    statistics: dict[str, Any]
    source_sha256: str
    samples_sha256: str


def load_evaluation_record(summary_path: Path) -> EvaluationRecord:
    summary_path = summary_path.resolve()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    sample_name = summary.get("samples_file", "samples.jsonl")
    samples_path = (summary_path.parent / sample_name).resolve()
    if samples_path.parent != summary_path.parent or samples_path.suffix != ".jsonl":
        raise ValueError("Sample records must stay beside their evaluation summary")
    with samples_path.open(encoding="utf-8") as stream:
        samples = [json.loads(line) for line in stream]
    if summary.get("status") != "completed":
        raise ValueError("Only completed evaluations can be registered as results")
    if len(samples) != summary["completed_examples"] or not samples:
        raise ValueError("Sample count does not match evaluation summary")
    ids = [sample["id"] for sample in samples]
    if len(set(ids)) != len(ids):
        raise ValueError("Evaluation sample IDs must be unique")
    counts = Counter(sample["verification"]["outcome"] for sample in samples)
    if any(outcome not in OUTCOMES for outcome in counts):
        raise ValueError("Unknown verification outcome")
    for sample in samples:
        if sample["verification"]["reward"] != int(
            sample["verification"]["outcome"] == "correct"
        ):
            raise ValueError("Reward and verification outcome disagree")
    if any(counts[name] != summary["outcome_counts"][name] for name in OUTCOMES):
        raise ValueError("Outcome counts do not match evaluation summary")
    lengths = [sample["generation"]["generated_tokens"] for sample in samples]
    seconds = [sample["generation"]["generation_seconds"] for sample in samples]
    total_tokens, total_seconds = sum(lengths), sum(seconds)
    if total_tokens != summary["generated_tokens_total"]:
        raise ValueError("Generated token cost does not match source summary")
    if not math.isclose(
        total_seconds, summary["generation_seconds_total"], rel_tol=1e-10, abs_tol=1e-8
    ):
        raise ValueError("Generation duration does not match source summary")
    accuracy = counts["correct"] / len(samples)
    if not math.isclose(accuracy, summary["greedy_accuracy"], rel_tol=0, abs_tol=1e-12):
        raise ValueError("Accuracy does not match per-example outcomes")

    outcome_stats = []
    for name in OUTCOMES:
        selected = [
            sample for sample in samples if sample["verification"]["outcome"] == name
        ]
        length_stats = _length_statistics(
            [sample["generation"]["generated_tokens"] for sample in selected]
        )
        duration = sum(
            sample["generation"]["generation_seconds"] for sample in selected
        )
        outcome_stats.append(
            {
                "outcome": name,
                "count": len(selected),
                "fraction": len(selected) / len(samples),
                "length": length_stats,
                "generation_seconds": duration,
                "token_cost_fraction": length_stats["total"] / total_tokens
                if total_tokens
                else 0,
                "time_cost_fraction": duration / total_seconds if total_seconds else 0,
            }
        )
    bins = []
    for start in range(1, max(lengths) + 1, 64):
        chosen = [
            sample
            for sample in samples
            if start <= sample["generation"]["generated_tokens"] < start + 64
        ]
        correct = sum(sample["verification"]["reward"] for sample in chosen)
        bins.append(
            {
                "lower": start,
                "upper": start + 63,
                "correct": correct,
                "not_correct": len(chosen) - correct,
            }
        )
    stats = {
        "examples": len(samples),
        "correct": counts["correct"],
        "greedy_accuracy": accuracy,
        "accuracy_95pct_wilson": wilson_interval(counts["correct"], len(samples)),
        "interval_scope": "descriptive_single_run_not_method_difference_or_cross_seed_variance",
        "percentile_method": "linear_position_p_times_n_minus_1",
        "length": _length_statistics(lengths),
        "generation_seconds": total_seconds,
        "elapsed_seconds": summary["elapsed_seconds"],
        "outcomes": outcome_stats,
        "length_bins_64": bins,
        # 单个 run 不定义提升；只能在找到同协议参照后作配对比较。
        "improvement_vs_previous_pp": None,
    }
    return EvaluationRecord(
        summary_path,
        samples_path,
        summary,
        samples,
        stats,
        sha256_file(summary_path),
        sha256_file(samples_path),
    )


def comparable_evaluations(
    reference: EvaluationRecord, current: EvaluationRecord
) -> dict[str, Any]:
    reasons = []
    for label, record in (("reference", reference), ("current", current)):
        if (
            record.summary.get("provisional")
            or record.summary.get("mode") != "validation"
        ):
            reasons.append(f"{label}: evaluation is not a full frozen validation run")
        if not record.summary.get("validation_sha256") or not record.summary.get(
            "evaluation_parameters"
        ):
            reasons.append(f"{label}: protocol identity is incomplete")
        if not all(
            record.summary.get("fingerprints", {}).get(key)
            for key in ("verifier_config", "verifier_implementation")
        ):
            reasons.append(
                f"{label}: reward implementation/configuration is not fingerprinted"
            )
    if reference.summary.get("validation_sha256") != current.summary.get(
        "validation_sha256"
    ):
        reasons.append("validation membership/content differs")
    if reference.summary.get("evaluation_parameters") != current.summary.get(
        "evaluation_parameters"
    ):
        reasons.append("prompt, budget, seed or answer tolerance differs")
    for key in ("verifier_config", "verifier_implementation"):
        if reference.summary.get("fingerprints", {}).get(key) != current.summary.get(
            "fingerprints", {}
        ).get(key):
            reasons.append(f"{key} differs; review protocol before comparing")
    first = {sample["id"]: sample for sample in reference.samples}
    second = {sample["id"]: sample for sample in current.samples}
    if first.keys() != second.keys():
        reasons.append("evaluated question IDs differ")
    else:
        for sample_id, left in first.items():
            right = second[sample_id]
            if (
                left["reference_solution"] != right["reference_solution"]
                or left["generation"]["prompt"] != right["generation"]["prompt"]
            ):
                reasons.append("question prompt or reference answer differs")
                break
            for setting in (
                "do_sample",
                "num_beams",
                "repetition_penalty",
                "max_new_tokens",
            ):
                if (
                    setting not in left["generation"]
                    or setting not in right["generation"]
                ):
                    reasons.append(
                        f"effective generation setting is missing: {setting}"
                    )
                    break
                if left["generation"][setting] != right["generation"][setting]:
                    reasons.append(f"effective generation setting differs: {setting}")
                    break
            if reasons:
                break
    if reasons:
        return {"comparable": False, "reasons": reasons, "accuracy_delta_pp": None}
    improved = regressed = 0
    for sample_id, previous in first.items():
        old = previous["verification"]["reward"]
        new = second[sample_id]["verification"]["reward"]
        improved += int(new == 1 and old == 0)
        regressed += int(old == 1 and new == 0)
    return {
        "comparable": True,
        "reasons": [],
        "accuracy_delta_pp": 100 * (improved - regressed) / len(first),
        "improved_examples": improved,
        "regressed_examples": regressed,
        "unchanged_examples": len(first) - improved - regressed,
        "interpretation": "paired descriptive difference, not causal or significance evidence",
    }


def record_local_stage(
    record: EvaluationRecord,
    *,
    report_root: Path,
    stage: str,
    algorithm: str,
    run_id: str,
    run_name: str,
    forge_url: str,
    project_root: Path,
) -> Path:
    run_dir = report_root / "runs"
    notes_dir = report_root / "notes"
    run_dir.mkdir(parents=True, exist_ok=True)
    notes_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / f"{run_id}.yaml"
    if path.exists():
        saved = yaml.safe_load(path.read_text(encoding="utf-8"))
        if (
            saved["source"]["summary_sha256"] != record.source_sha256
            or saved["source"]["samples_sha256"] != record.samples_sha256
        ):
            raise ValueError(
                "An experiment record cannot be overwritten with different source data"
            )
        return path
    entry = {
        "schema_version": 1,
        "id": run_id,
        "name": run_name,
        "stage": stage,
        "algorithm": algorithm,
        "job_type": "eval",
        "evaluation_scope": record.summary["mode"],
        "provisional": record.summary["provisional"],
        "training_seed": record.summary.get("training_seed"),
        "evaluation_seed": record.summary["evaluation_parameters"]["seed"],
        "source": {
            "summary": os.path.relpath(record.summary_path, project_root),
            "samples": os.path.relpath(record.samples_path, project_root),
            "summary_sha256": record.source_sha256,
            "samples_sha256": record.samples_sha256,
        },
        "model": {
            "id": record.summary["model_id"],
            "revision": record.summary["revision"],
        },
        "statistics": record.statistics,
        "forge_url": forge_url,
        "notes": f"../notes/{run_id}.yaml",
    }
    with path.open("x", encoding="utf-8") as stream:
        yaml.safe_dump(entry, stream, allow_unicode=True, sort_keys=False)
    notes_path = notes_dir / f"{run_id}.yaml"
    if not notes_path.exists():
        notes = {
            "stage": stage,
            "algorithm": algorithm,
            "objective": "",
            "observations": [],
            "hypotheses_pending_verification": [],
            "limitations": [],
            "next_actions": [],
            "owner_causal_conclusions": [],
        }
        with notes_path.open("x", encoding="utf-8") as stream:
            yaml.safe_dump(notes, stream, allow_unicode=True, sort_keys=False)
    return path
