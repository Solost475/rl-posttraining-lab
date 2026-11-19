import argparse
import csv
import json
from pathlib import Path

import yaml

from monitor.experiments import comparable_evaluations, load_evaluation_record

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build an auditable overview from registered experiment records."
    )
    parser.add_argument("--report-root", type=Path, default=PROJECT_ROOT / "reports")
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "reports"
    )
    parser.add_argument(
        "--reference-id",
        help="Explicit Initial reference when several baselines are registered.",
    )
    args = parser.parse_args()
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
    overview = []
    for entry, record in entries:
        comparison = None
        if reference is not None and entry["id"] != reference[0]["id"]:
            comparison = comparable_evaluations(reference[1], record)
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
        "validation_loss",
        "validation_perplexity",
        "validation_token_accuracy",
        "source_training_run_id",
        "delta_vs_initial_pp",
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
    print(f"Recorded experiments: {len(overview)}")
    print("Overview:", args.output_dir / "experiments.csv")
    print(
        "Undefined improvements are blank, not zero; protocol mismatches are not compared."
    )


if __name__ == "__main__":
    main()
