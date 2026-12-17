"""汇总 E6 最终盲测（GSM8K test + MATH-500）统计检验、CSV/JSON 报表、PNG 图表与可选 Forge 补传。"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import yaml

from eval.final_test import record_final_registry, upload_final_eval_to_forge
from monitor.experiments import (
    EvaluationRecord,
    export_registry_summary,
    load_evaluation_record,
)
from monitor.final_plots import (
    paired_test_comparison,
    pearson_r,
    plot_generalization_scatter,
    plot_gsm8k_val_vs_test,
    plot_math500_accuracy,
    plot_math500_level_heatmap,
    sort_algorithms,
    spearman_rho,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_final_benchmark_records(
    report_root: Path, benchmark: str
) -> dict[str, tuple[dict[str, Any], EvaluationRecord]]:
    directory = report_root / "final_runs" / benchmark
    if not directory.exists():
        return {}
    loaded: dict[str, tuple[dict[str, Any], EvaluationRecord]] = {}
    protocol_fps: set[str] = set()
    for path in sorted(directory.glob("*.yaml")):
        entry = yaml.safe_load(path.read_text(encoding="utf-8"))
        source = entry["source"]
        rec = load_evaluation_record(PROJECT_ROOT / source["summary"])
        if (
            rec.source_sha256 != source["summary_sha256"]
            or rec.samples_sha256 != source["samples_sha256"]
        ):
            raise ValueError(f"Immutable final test source changed for {path}")
        fp = str(entry["protocol_fingerprint"])
        protocol_fps.add(fp)
        label = str(entry.get("display_label") or entry["algorithm"])
        loaded[label] = (entry, rec)
    if len(protocol_fps) > 1:
        raise ValueError(
            f"Protocol fingerprint mismatch across registered runs in {benchmark}: {protocol_fps}"
        )
    return loaded


def _outcome_count(rec: EvaluationRecord, name: str) -> int:
    for item in rec.statistics["outcomes"]:
        if item["outcome"] == name:
            return int(item["count"])
    return 0


def _outcome_mean_len(rec: EvaluationRecord, name: str) -> float | None:
    for item in rec.statistics["outcomes"]:
        if item["outcome"] == name:
            val = item["length"]["mean"]
            return float(val) if val is not None else None
    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build auditable E6 final blind test summary, McNemar tests, and PNG charts."
    )
    parser.add_argument("--report-root", type=Path, default=PROJECT_ROOT / "reports")
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "reports"
    )
    parser.add_argument(
        "--plots-dir", type=Path, default=PROJECT_ROOT / "outputs" / "plots"
    )
    parser.add_argument(
        "--tracking-config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "forge.yaml",
    )
    parser.add_argument(
        "--sync-forge",
        action="store_true",
        help="Upload any registered final runs that do not yet have a forge_run_id.",
    )
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument(
        "--registry-only",
        action="store_true",
        help="Export recorded YAML scores without local run files.",
    )
    args = parser.parse_args()

    report_root = args.report_root.expanduser().resolve()
    if args.registry_only and args.sync_forge:
        parser.error("--sync-forge requires local per-question records")
    if not args.sync_forge and export_registry_summary(
        report_root,
        PROJECT_ROOT,
        args.output_dir,
        final=True,
        registry_only=args.registry_only,
    ):
        return
    gsm_final = _load_final_benchmark_records(report_root, "gsm8k_test")
    math_final = _load_final_benchmark_records(report_root, "math500_test")

    if args.sync_forge:
        tracking_cfg = args.tracking_config.expanduser().resolve()
        for bench_name, mapping in (
            ("gsm8k_test", gsm_final),
            ("math500_test", math_final),
        ):
            for algo in sort_algorithms(list(mapping.keys())):
                entry, rec = mapping[algo]
                if entry.get("forge_run_id"):
                    continue
                rid, url = upload_final_eval_to_forge(
                    rec.summary_path, tracking_config_path=tracking_cfg
                )
                record_final_registry(
                    rec.summary_path,
                    report_root=report_root,
                    project_root=PROJECT_ROOT,
                    forge_run_id=rid,
                    forge_url=url,
                )
                entry["forge_run_id"] = rid
                entry["forge_url"] = url
                print(f"Synced Forge {bench_name}/{algo}: {rid} -> {url}", flush=True)

    # 加载验证集基线作 Val vs Test 对照（优先按 display_label 区分同算法不同版本）
    val_map: dict[str, tuple[dict[str, Any], EvaluationRecord]] = {}
    for path in sorted((report_root / "runs").glob("*.yaml")):
        entry = yaml.safe_load(path.read_text(encoding="utf-8"))
        rec = load_evaluation_record(PROJECT_ROOT / entry["source"]["summary"])
        label = str(entry.get("display_label") or entry["algorithm"])
        val_map[label] = (entry, rec)

    all_algos = sort_algorithms(list(set(val_map) | set(gsm_final) | set(math_final)))
    gsm_init = gsm_final["Initial"][1] if "Initial" in gsm_final else None
    gsm_dpo = gsm_final["DPO"][1] if "DPO" in gsm_final else None
    math_init = math_final["Initial"][1] if "Initial" in math_final else None
    math_dpo = math_final["DPO"][1] if "DPO" in math_final else None

    rows: list[dict[str, Any]] = []
    math_level_matrix: dict[str, dict[str, float]] = {}
    math_level_counts: dict[str, int] = {}
    math_subject_matrix: dict[str, dict[str, float]] = {}
    math_subject_counts: dict[str, int] = {}

    for algo in all_algos:
        row: dict[str, Any] = {"algorithm": algo}
        if algo in val_map:
            _, vrec = val_map[algo]
            row["gsm8k_val_correct"] = vrec.statistics["correct"]
            row["gsm8k_val_pct"] = 100.0 * vrec.statistics["greedy_accuracy"]
        if algo in gsm_final:
            g_entry, grec = gsm_final[algo]
            g_acc = 100.0 * grec.statistics["greedy_accuracy"]
            g_ci = grec.statistics["accuracy_95pct_wilson"]
            row.update(
                {
                    "gsm8k_test_examples": grec.statistics["examples"],
                    "gsm8k_test_correct": grec.statistics["correct"],
                    "gsm8k_test_pct": g_acc,
                    "gsm8k_test_ci_low_pct": 100.0 * g_ci[0],
                    "gsm8k_test_ci_high_pct": 100.0 * g_ci[1],
                    "gsm8k_val_to_test_gap_pp": (
                        g_acc - row["gsm8k_val_pct"] if "gsm8k_val_pct" in row else None
                    ),
                    "gsm8k_test_fmt_fail": _outcome_count(grec, "format_failure"),
                    "gsm8k_test_parse_fail": _outcome_count(grec, "parse_failure"),
                    "gsm8k_test_truncated": _outcome_count(grec, "truncated"),
                    "gsm8k_test_mean_tokens": grec.statistics["length"]["mean"],
                    "gsm8k_test_p95_tokens": grec.statistics["length"]["p95"],
                    "gsm8k_test_correct_mean_tokens": _outcome_mean_len(
                        grec, "correct"
                    ),
                    "gsm8k_test_incorrect_mean_tokens": _outcome_mean_len(
                        grec, "incorrect"
                    ),
                    "gsm8k_test_total_tokens": grec.statistics["length"]["total"],
                    "gsm8k_test_gen_seconds": grec.statistics["generation_seconds"],
                    "gsm8k_test_forge_id": g_entry.get("forge_run_id"),
                }
            )
            if gsm_init is not None and algo != "Initial":
                c_init = paired_test_comparison(gsm_init, grec)
                row.update(
                    {
                        "gsm8k_test_delta_vs_init_pp": c_init["delta_pp"],
                        "gsm8k_test_imp_vs_init": c_init["improved"],
                        "gsm8k_test_reg_vs_init": c_init["regressed"],
                        "gsm8k_test_p_vs_init": c_init["mcnemar_p"],
                    }
                )
            if gsm_dpo is not None and algo != "DPO":
                c_dpo = paired_test_comparison(gsm_dpo, grec)
                row.update(
                    {
                        "gsm8k_test_delta_vs_dpo_pp": c_dpo["delta_pp"],
                        "gsm8k_test_p_vs_dpo": c_dpo["mcnemar_p"],
                    }
                )

        if algo in math_final:
            m_entry, mrec = math_final[algo]
            m_acc = 100.0 * mrec.statistics["greedy_accuracy"]
            m_ci = mrec.statistics["accuracy_95pct_wilson"]
            row.update(
                {
                    "math500_examples": mrec.statistics["examples"],
                    "math500_correct": mrec.statistics["correct"],
                    "math500_pct": m_acc,
                    "math500_ci_low_pct": 100.0 * m_ci[0],
                    "math500_ci_high_pct": 100.0 * m_ci[1],
                    "math500_fmt_fail": _outcome_count(mrec, "format_failure"),
                    "math500_parse_fail": _outcome_count(mrec, "parse_failure"),
                    "math500_truncated": _outcome_count(mrec, "truncated"),
                    "math500_mean_tokens": mrec.statistics["length"]["mean"],
                    "math500_p95_tokens": mrec.statistics["length"]["p95"],
                    "math500_total_tokens": mrec.statistics["length"]["total"],
                    "math500_gen_seconds": mrec.statistics["generation_seconds"],
                    "math500_forge_id": m_entry.get("forge_run_id"),
                }
            )
            if math_init is not None and algo != "Initial":
                c_init = paired_test_comparison(math_init, mrec)
                row.update(
                    {
                        "math500_delta_vs_init_pp": c_init["delta_pp"],
                        "math500_imp_vs_init": c_init["improved"],
                        "math500_reg_vs_init": c_init["regressed"],
                        "math500_p_vs_init": c_init["mcnemar_p"],
                    }
                )
            if math_dpo is not None and algo != "DPO":
                c_dpo = paired_test_comparison(math_dpo, mrec)
                row.update(
                    {
                        "math500_delta_vs_dpo_pp": c_dpo["delta_pp"],
                        "math500_p_vs_dpo": c_dpo["mcnemar_p"],
                    }
                )
            by_level = m_entry.get("by_level") or mrec.summary.get("by_level") or {}
            if by_level:
                math_level_matrix[algo] = {
                    str(lvl): float(info["accuracy_pct"])
                    for lvl, info in by_level.items()
                }
                for lvl, info in by_level.items():
                    math_level_counts[str(lvl)] = int(info["examples"])
                    row[f"math500_L{lvl}_pct"] = float(info["accuracy_pct"])
            by_subj = m_entry.get("by_subject") or mrec.summary.get("by_subject") or {}
            if by_subj:
                math_subject_matrix[algo] = {
                    str(subj): float(info["accuracy_pct"])
                    for subj, info in by_subj.items()
                }
                for subj, info in by_subj.items():
                    math_subject_counts[str(subj)] = int(info["examples"])
        rows.append(row)

    # 计算关键两两 McNemar 矩阵与秩相关性
    pairwise: dict[str, dict[str, dict[str, Any]]] = {}
    for bench_name, mapping in (
        ("gsm8k_test", gsm_final),
        ("math500_test", math_final),
    ):
        algos_b = sort_algorithms(list(mapping.keys()))
        mat: dict[str, dict[str, Any]] = {}
        for a in algos_b:
            for b in algos_b:
                if a == b:
                    continue
                mat[f"{b}_vs_{a}"] = paired_test_comparison(
                    mapping[a][1], mapping[b][1]
                )
        pairwise[bench_name] = mat

    both_gsm = [r for r in rows if "gsm8k_val_pct" in r and "gsm8k_test_pct" in r]
    both_xd = [r for r in rows if "gsm8k_test_pct" in r and "math500_pct" in r]
    correlations = {
        "gsm8k_val_vs_test": {
            "n_methods": len(both_gsm),
            "spearman_rho": spearman_rho(
                [r["gsm8k_val_pct"] for r in both_gsm],
                [r["gsm8k_test_pct"] for r in both_gsm],
            ),
            "pearson_r": pearson_r(
                [r["gsm8k_val_pct"] for r in both_gsm],
                [r["gsm8k_test_pct"] for r in both_gsm],
            ),
        },
        "gsm8k_test_vs_math500": {
            "n_methods": len(both_xd),
            "spearman_rho": spearman_rho(
                [r["gsm8k_test_pct"] for r in both_xd],
                [r["math500_pct"] for r in both_xd],
            ),
            "pearson_r": pearson_r(
                [r["gsm8k_test_pct"] for r in both_xd],
                [r["math500_pct"] for r in both_xd],
            ),
        },
    }

    out_dir = args.output_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "rows": rows,
        "correlations": correlations,
        "math500_level_counts": math_level_counts,
        "math500_level_matrix": math_level_matrix,
        "math500_subject_counts": math_subject_counts,
        "math500_subject_matrix": math_subject_matrix,
        "pairwise_mcnemar": pairwise,
    }
    (out_dir / "final_summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    columns = [
        "algorithm",
        "gsm8k_val_pct",
        "gsm8k_test_correct",
        "gsm8k_test_pct",
        "gsm8k_test_delta_vs_init_pp",
        "gsm8k_test_p_vs_init",
        "gsm8k_test_delta_vs_dpo_pp",
        "gsm8k_test_p_vs_dpo",
        "gsm8k_val_to_test_gap_pp",
        "gsm8k_test_fmt_fail",
        "gsm8k_test_parse_fail",
        "gsm8k_test_truncated",
        "gsm8k_test_mean_tokens",
        "gsm8k_test_p95_tokens",
        "gsm8k_test_correct_mean_tokens",
        "gsm8k_test_incorrect_mean_tokens",
        "gsm8k_test_total_tokens",
        "gsm8k_test_gen_seconds",
        "math500_correct",
        "math500_pct",
        "math500_delta_vs_init_pp",
        "math500_p_vs_init",
        "math500_delta_vs_dpo_pp",
        "math500_p_vs_dpo",
        "math500_fmt_fail",
        "math500_parse_fail",
        "math500_truncated",
        "math500_mean_tokens",
        "math500_p95_tokens",
        "math500_L1_pct",
        "math500_L2_pct",
        "math500_L3_pct",
        "math500_L4_pct",
        "math500_L5_pct",
        "math500_total_tokens",
        "math500_gen_seconds",
    ]
    with (out_dir / "final_summary.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    generated: dict[str, Path] = {}
    if not args.no_plots:
        plots_dir = args.plots_dir.expanduser().resolve()
        if gsm_final:
            generated["final_gsm8k_val_vs_test"] = plot_gsm8k_val_vs_test(
                rows, plots_dir / "final_gsm8k_val_vs_test.png"
            )
        if math_final:
            generated["final_math500_accuracy"] = plot_math500_accuracy(
                rows, plots_dir / "final_math500_accuracy.png"
            )
        if math_level_matrix and math_level_counts:
            generated["final_math500_by_level"] = plot_math500_level_heatmap(
                math_level_matrix,
                math_level_counts,
                plots_dir / "final_math500_by_level.png",
            )
        if both_gsm and both_xd:
            generated["final_generalization_scatter"] = plot_generalization_scatter(
                rows, plots_dir / "final_generalization_scatter.png"
            )

    print(
        f"GSM8K test runs: {len(gsm_final)}, MATH-500 runs: {len(math_final)}",
        flush=True,
    )
    print("Summary CSV:", out_dir / "final_summary.csv")
    print("Correlations:", json.dumps(correlations, indent=2))
    for name, path in generated.items():
        print(f"  - plot {name}: {path}")


if __name__ == "__main__":
    main()
