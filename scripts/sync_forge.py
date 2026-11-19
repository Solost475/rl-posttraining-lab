import argparse
import json
from pathlib import Path

import yaml

from eval.sampling import record_local_sampling_stage
from monitor.experiments import load_evaluation_record, record_local_stage
from monitor.forge import (
    import_evaluation,
    import_sampling_evaluation,
    load_forge_config,
    run_name,
    update_stage_notes,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def notes_text(path: Path) -> str:
    if not path.is_file():
        return "Historical evaluation import. Source measurements are unchanged; this is not a new training or evaluation run."
    notes = yaml.safe_load(path.read_text(encoding="utf-8"))
    sections = [
        "# Stage record",
        str(notes.get("objective", "")),
        "Historical import of existing measurements; no model was rerun for this upload.",
    ]
    for key, label in (
        ("observations", "Observed facts"),
        ("hypotheses_pending_verification", "Hypotheses — not causal conclusions"),
        ("limitations", "Limitations"),
        ("next_actions", "Next actions"),
        ("owner_causal_conclusions", "Owner-reviewed causal conclusions"),
    ):
        sections.append(f"## {label}")
        values = notes.get(key, [])
        sections.extend(f"- {value}" for value in values)
        if not values:
            sections.append("Not yet recorded.")
    sources = notes.get("research_sources", [])
    if sources:
        sections.append("## Recording-method references")
        sections.extend(
            f"- [{source['title']}]({source['url']}): {source['supports']}"
            for source in sources
        )
    return "\n\n".join(sections)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Import a completed evaluation into the private Forge project."
    )
    parser.add_argument("--summary", required=True, type=Path)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--algorithm", required=True)
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "configs" / "forge.yaml"
    )
    parser.add_argument("--report-root", type=Path, default=PROJECT_ROOT / "reports")
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "forge"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and describe the import without logging in.",
    )
    parser.add_argument(
        "--update-notes",
        action="store_true",
        help="Explicitly replace Forge notes from the versioned local stage note.",
    )
    args = parser.parse_args()
    summary_path = args.summary.expanduser().resolve()
    raw_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    config = load_forge_config(args.config.expanduser().resolve())
    report_root = args.report_root.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()

    if raw_summary.get("mode") in ("validation_sampling", "validation_sampling_subset"):
        import hashlib

        source_sha = hashlib.sha256(summary_path.read_bytes()).hexdigest()
        run_id = f"import-{source_sha[:16]}"
        params = raw_summary["evaluation_parameters"]
        count = raw_summary["completed_examples"]
        num_samples = params["num_samples"]
        name = run_name(
            stage=args.stage,
            algorithm=args.algorithm,
            job_type="eval",
            dataset=f"gsm8k-val{count}-n{num_samples}",
            evaluation_seed=params["seed"],
            training_seed=raw_summary.get("training_seed"),
            suffix="import",
        )
        if args.dry_run:
            print(
                json.dumps(
                    {
                        "id": run_id,
                        "name": name,
                        "project": config.project,
                        "stage": args.stage,
                        "algorithm": args.algorithm,
                        "sampling_metrics": raw_summary["sampling_metrics"],
                    },
                    indent=2,
                )
            )
            return
        receipt = import_sampling_evaluation(
            summary_path,
            config,
            stage=args.stage,
            algorithm=args.algorithm,
            output_dir=output_dir,
            notes=notes_text(report_root / "notes" / f"{run_id}.yaml"),
        )
        if args.update_notes:
            update_stage_notes(
                config,
                receipt["id"],
                notes_text(report_root / "notes" / f"{run_id}.yaml"),
            )
            receipt["notes_updated"] = True
        local_record = record_local_sampling_stage(
            summary_path=summary_path,
            groups_path=summary_path.parent / raw_summary["groups_file"],
            difficulty_path=summary_path.parent / raw_summary["difficulty_file"],
            summary=raw_summary,
            report_root=report_root,
            stage=args.stage,
            algorithm=args.algorithm,
            run_id=receipt["id"],
            run_name=receipt["name"],
            forge_url=receipt["url"],
            project_root=PROJECT_ROOT,
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / f"{run_id}.json").write_text(
            json.dumps(
                {
                    **receipt,
                    "source_sha256": source_sha,
                    "local_record": str(local_record),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(json.dumps({**receipt, "local_record": str(local_record)}, indent=2))
        return

    record = load_evaluation_record(summary_path)
    run_id = f"import-{record.source_sha256[:16]}"
    seed = record.summary["evaluation_parameters"]["seed"]
    name = run_name(
        stage=args.stage,
        algorithm=args.algorithm,
        job_type="eval",
        dataset=f"gsm8k-val{record.statistics['examples']}",
        evaluation_seed=seed,
        suffix="import",
    )
    if args.dry_run:
        print(
            json.dumps(
                {
                    "id": run_id,
                    "name": name,
                    "project": config.project,
                    "stage": args.stage,
                    "algorithm": args.algorithm,
                    "statistics": record.statistics,
                },
                indent=2,
            )
        )
        return
    receipt = import_evaluation(
        record,
        config,
        stage=args.stage,
        algorithm=args.algorithm,
        output_dir=output_dir,
        notes=notes_text(report_root / "notes" / f"{run_id}.yaml"),
    )
    if args.update_notes:
        update_stage_notes(
            config, receipt["id"], notes_text(report_root / "notes" / f"{run_id}.yaml")
        )
        receipt["notes_updated"] = True
    local_record = record_local_stage(
        record,
        report_root=report_root,
        stage=args.stage,
        algorithm=args.algorithm,
        run_id=receipt["id"],
        run_name=receipt["name"],
        forge_url=receipt["url"],
        project_root=PROJECT_ROOT,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = output_dir / f"{run_id}.json"
    receipt_path.write_text(
        json.dumps(
            {
                **receipt,
                "source_sha256": record.source_sha256,
                "local_record": str(local_record),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({**receipt, "local_record": str(local_record)}, indent=2))


if __name__ == "__main__":
    main()
