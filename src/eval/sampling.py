"""GSM8K 固定验证集多样本温度采样评测、无偏 Pass@k 与初始难度分组。"""

import hashlib
import json
import math
import os
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter
from typing import Any

import torch
import yaml

from eval import pass_at_k as pass_k_module
from eval.gsm8k import (
    OUTCOMES,
    EvaluationConfig,
    load_evaluation_config,
    load_validation,
    manual_review_count,
    render_prompt,
    sha256_file,
)
from eval.pass_at_k import (
    aggregate_sampling_metrics,
    default_k_values,
    summarize_question_group,
    validate_k_values,
)
from rewards import verifier as verifier_module
from rewards.verifier import load_verifier_config, verify_response
from rollout import hf_backend
from rollout.hf_backend import generate_grouped, load_initial, read_initial_manifest


@dataclass(frozen=True)
class SamplingEvaluationConfig:
    path: Path
    base_evaluation: EvaluationConfig
    seed: int
    num_samples: int
    batch_size: int
    temperature: float
    top_p: float
    top_k: int
    k_values: list[int]
    tracking_config: Path | None = None
    report_root: Path | None = None
    stage: str = "E0.5"
    algorithm: str = "Initial"
    checkpoint_manifest: Path | None = None


def load_sampling_config(path: Path) -> SamplingEvaluationConfig:
    path = path.expanduser().resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    base = load_evaluation_config((path.parent / raw["evaluation_config"]).resolve())

    seed = raw.get("seed", base.seed)
    num_samples = raw["num_samples"]
    batch_size = raw.get("batch_size", 8)
    temperature = raw.get("temperature", 1.0)
    top_p = raw.get("top_p", 1.0)
    top_k = raw.get("top_k", 0)
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if type(num_samples) is not int or num_samples < 1:
        raise ValueError("num_samples must be a positive integer")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if (
        type(temperature) is bool
        or not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or temperature <= 0
    ):
        raise ValueError("temperature must be a finite positive number")
    if (
        type(top_p) is bool
        or not isinstance(top_p, (int, float))
        or not math.isfinite(top_p)
        or top_p <= 0
        or top_p > 1
    ):
        raise ValueError("top_p must be in (0, 1]")
    if type(top_k) is not int or top_k < 0:
        raise ValueError("top_k must be a nonnegative integer")

    raw_k = raw.get("k_values")
    k_values = (
        default_k_values(num_samples)
        if raw_k is None
        else validate_k_values(raw_k, num_samples)
    )
    tracking_raw = raw.get("tracking_config")
    tracking_config = (
        (path.parent / tracking_raw).resolve()
        if tracking_raw
        else base.tracking_config
        if "tracking_config" not in raw
        else None
    )
    report_raw = raw.get("report_root")
    report_root = (
        (path.parent / report_raw).resolve()
        if report_raw
        else base.report_root
        if "report_root" not in raw
        else None
    )
    checkpoint_raw = raw.get("checkpoint_manifest")
    return SamplingEvaluationConfig(
        path=path,
        base_evaluation=base,
        seed=seed,
        num_samples=num_samples,
        batch_size=batch_size,
        temperature=float(temperature),
        top_p=float(top_p),
        top_k=top_k,
        k_values=k_values,
        tracking_config=tracking_config,
        report_root=report_root,
        stage=raw.get("stage", "E0.5"),
        algorithm=raw.get("algorithm", base.algorithm),
        checkpoint_manifest=(path.parent / checkpoint_raw).resolve()
        if checkpoint_raw
        else None,
    )


def _sampling_fingerprints(
    config: SamplingEvaluationConfig,
    absolute_tolerance: str,
    *,
    count: int,
    subset: bool,
) -> dict[str, str]:
    base = config.base_evaluation
    files = {
        "sampling_config": config.path,
        "evaluation_config": base.path,
        "data_manifest": base.data_manifest,
        "model_manifest": base.model_manifest,
        "verifier_config": base.verifier_config,
        "review_cases": base.review_cases,
        "sampling_evaluator_implementation": Path(__file__),
        "pass_at_k_implementation": Path(pass_k_module.__file__),
        "backend_implementation": Path(hf_backend.__file__),
        "verifier_implementation": Path(verifier_module.__file__),
    }
    if config.tracking_config is not None:
        files["tracking_config"] = config.tracking_config
    if config.checkpoint_manifest is not None:
        files["checkpoint_loader_implementation"] = (
            Path(__file__).resolve().parents[1] / "rollout" / "checkpoints.py"
        )
    fingerprints = {name: sha256_file(path) for name, path in files.items()}
    # batch_size 仅控制并行吞吐，不改变问题集合、采样数或温度协议。
    parameters = {
        "seed": config.seed,
        "max_new_tokens": base.max_new_tokens,
        "prompt_template": base.prompt_template,
        "absolute_tolerance": absolute_tolerance,
        "requested_examples": count,
        "provisional": subset,
        "do_sample": True,
        "num_samples": config.num_samples,
        "temperature": config.temperature,
        "top_p": config.top_p,
        "top_k": config.top_k,
        "k_values": config.k_values,
    }
    fingerprints["protocol_parameters"] = hashlib.sha256(
        json.dumps(parameters, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return fingerprints


def record_local_sampling_stage(
    *,
    summary_path: Path,
    groups_path: Path,
    difficulty_path: Path,
    summary: dict[str, Any],
    report_root: Path,
    stage: str,
    algorithm: str,
    run_id: str,
    run_name: str,
    forge_url: str,
    project_root: Path,
) -> Path:
    """独立保存在 sampling_runs 下，避免与单条贪心评测的 runs 目录混淆。"""
    run_dir = report_root / "sampling_runs"
    notes_dir = report_root / "notes"
    run_dir.mkdir(parents=True, exist_ok=True)
    notes_dir.mkdir(parents=True, exist_ok=True)
    summary_sha = sha256_file(summary_path)
    groups_sha = sha256_file(groups_path)
    difficulty_sha = sha256_file(difficulty_path)

    path = run_dir / f"{run_id}.yaml"
    if path.exists():
        saved = yaml.safe_load(path.read_text(encoding="utf-8"))
        if (
            saved["source"]["summary_sha256"] != summary_sha
            or saved["source"]["groups_sha256"] != groups_sha
        ):
            raise ValueError(
                "A sampling experiment record cannot be overwritten with different source data"
            )
        return path

    entry = {
        "schema_version": 1,
        "id": run_id,
        "name": run_name,
        "stage": stage,
        "algorithm": algorithm,
        "job_type": "eval",
        "evaluation_scope": summary["mode"],
        "provisional": summary["provisional"],
        "training_seed": summary.get("training_seed"),
        "evaluation_seed": summary["evaluation_parameters"]["seed"],
        "source": {
            "summary": os.path.relpath(summary_path, project_root),
            "groups": os.path.relpath(groups_path, project_root),
            "difficulty_groups": os.path.relpath(difficulty_path, project_root),
            "summary_sha256": summary_sha,
            "groups_sha256": groups_sha,
            "difficulty_groups_sha256": difficulty_sha,
        },
        "model": {
            "id": summary["model_id"],
            "revision": summary["revision"],
        },
        "evaluation_parameters": summary["evaluation_parameters"],
        "sampling_metrics": summary["sampling_metrics"],
        "cost": {
            "generated_tokens_total": summary["generated_tokens_total"],
            "generation_seconds_total": summary["generation_seconds_total"],
            "elapsed_seconds": summary["elapsed_seconds"],
        },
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


def evaluate_sampling_validation(
    config: SamplingEvaluationConfig,
    output_root: Path,
    *,
    limit: int | None = None,
) -> dict[str, Any]:
    from monitor.reporting import build_report, write_report

    base = config.base_evaluation
    data_manifest, validation = load_validation(base.data_manifest)
    count = len(validation) if limit is None else limit
    if type(count) is not int or count < 1 or count > len(validation):
        raise ValueError(
            "limit must be positive and no larger than the validation split"
        )
    subset = count < len(validation)
    review_count = manual_review_count(base.review_cases)
    if not subset and review_count < 20:
        raise ValueError(
            "Full validation requires at least 20 manually checked verifier cases"
        )
    verifier_config = load_verifier_config(base.verifier_config)

    if config.checkpoint_manifest is not None:
        from rollout.checkpoints import read_checkpoint

        model_manifest = read_checkpoint(
            config.checkpoint_manifest, base.model_manifest
        )
        ancestry = model_manifest["provenance"]
        if (
            ancestry["validation_sha256"]
            != data_manifest["splits"]["validation"]["sha256"]
            or ancestry["prompt_template"] != base.prompt_template
        ):
            raise ValueError(
                "Checkpoint validation membership/prompt differs from this protocol"
            )
    else:
        model_manifest = read_initial_manifest(base.model_manifest)

    algorithm = model_manifest.get("algorithm", config.algorithm)
    stage = model_manifest.get("stage", config.stage)
    fingerprints = _sampling_fingerprints(
        config, str(verifier_config.absolute_tolerance), count=count, subset=subset
    )
    if config.checkpoint_manifest is not None:
        fingerprints["checkpoint_manifest"] = model_manifest[
            "checkpoint_manifest_sha256"
        ]

    output_root.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix="gsm8k-sampling-", dir=output_root))
    groups_path = run_dir / "groups.jsonl"
    difficulty_path = run_dir / "difficulty_groups.json"
    mode = "validation_sampling_subset" if subset else "validation_sampling"

    summary: dict[str, Any] = {
        "mode": mode,
        "stage": stage,
        "algorithm": algorithm,
        "status": "running",
        "provisional": subset,
        "manual_review_count": review_count,
        "requested_examples": count,
        "validation_total": len(validation),
        "model_id": model_manifest["model_id"],
        "revision": model_manifest["revision"],
        "training_seed": model_manifest.get("training_seed"),
        "initial_revision": model_manifest.get(
            "initial_revision", model_manifest["revision"]
        ),
        "checkpoint_manifest_sha256": model_manifest.get("checkpoint_manifest_sha256"),
        "source_training_run_id": model_manifest.get("provenance", {}).get(
            "forge_training_run_id"
        ),
        "data_source": data_manifest["source"],
        "validation_sha256": data_manifest["splits"]["validation"]["sha256"],
        "fingerprints": fingerprints,
        "evaluation_parameters": {
            "seed": config.seed,
            "max_new_tokens": base.max_new_tokens,
            "prompt_template": base.prompt_template,
            "absolute_tolerance": str(verifier_config.absolute_tolerance),
            "do_sample": True,
            "num_samples": config.num_samples,
            "batch_size": config.batch_size,
            "temperature": config.temperature,
            "top_p": config.top_p,
            "top_k": config.top_k,
            "k_values": config.k_values,
        },
        "groups_file": groups_path.name,
        "difficulty_file": difficulty_path.name,
        "run_directory": str(run_dir),
        "cost_scope": "all_successfully_returned_generations_including_unscored_responses",
        "timing_scope": "elapsed_includes_optional_tracking_setup_and_logging_excludes_final_cloud_sync",
    }

    outcomes = Counter({outcome: 0 for outcome in OUTCOMES})
    question_summaries: list[dict[str, Any]] = []
    attempted_generations = 0
    successful_generations = 0
    completed_examples = 0
    generated_tokens = 0
    generation_seconds = 0.0
    failed_stage = "model_load"
    current_id: str | None = None
    started = perf_counter()
    tracker = None

    try:
        if config.tracking_config is not None:
            from monitor.forge import ForgeRun, load_forge_config

            failed_stage = "tracking_setup"
            tracking = load_forge_config(config.tracking_config)
            summary["tracking_enabled"] = tracking.enabled
            if tracking.enabled:
                tracking_started = perf_counter()
                tracker = ForgeRun(
                    tracking,
                    stage=stage,
                    algorithm=algorithm,
                    job_type="eval",
                    dataset=(
                        f"gsm8k-val{count}-n{config.num_samples}"
                        + ("-subset" if subset else "")
                    ),
                    run_id=None,
                    run_config={
                        "evaluation_seed": config.seed,
                        "training_seed": model_manifest.get("training_seed"),
                        "provisional": subset,
                        "model_id": model_manifest["model_id"],
                        "model_revision": model_manifest["revision"],
                        "data_source": data_manifest["source"],
                        "evaluation_parameters": summary["evaluation_parameters"],
                        "fingerprints": fingerprints,
                    },
                    output_dir=run_dir / "forge",
                    notes=(
                        "Live multi-sample temperature evaluation (Pass@k, group variance, and difficulty stratification). "
                        "Sampled Pass@1 is distinct from deterministic greedy accuracy."
                    ),
                )
                summary["tracking_setup_seconds"] = perf_counter() - tracking_started
                summary["forge_run_id"] = tracker.run.id
                summary["forge_run_url"] = tracker.url
            failed_stage = "model_load"

        torch.manual_seed(config.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(config.seed)

        if config.checkpoint_manifest is not None:
            from rollout.checkpoints import load_checkpoint

            manifest, tokenizer, model = load_checkpoint(
                config.checkpoint_manifest, base.model_manifest
            )
        else:
            manifest, tokenizer, model = load_initial(base.model_manifest)
        summary.update(build_report(manifest, tokenizer, model, mode=mode))

        selected_rows = validation[:count]
        with groups_path.open("x", encoding="utf-8", newline="\n") as stream:
            for batch_start in range(0, count, config.batch_size):
                batch_rows = selected_rows[
                    batch_start : batch_start + config.batch_size
                ]
                current_id = batch_rows[0]["id"]
                failed_stage = "generation"
                attempted_generations += len(batch_rows) * config.num_samples
                prompts = [
                    render_prompt(base.prompt_template, row["question"])
                    for row in batch_rows
                ]
                grouped_generations = generate_grouped(
                    tokenizer,
                    model,
                    prompts,
                    max_new_tokens=base.max_new_tokens,
                    num_samples=config.num_samples,
                    do_sample=True,
                    temperature=config.temperature,
                    top_p=config.top_p,
                    top_k=config.top_k,
                )
                # 先完整入账已返回的所有采样成本，防止后续某条验证异常丢失本批生成成本。
                for group in grouped_generations:
                    successful_generations += len(group)
                    generated_tokens += sum(
                        int(item["generated_tokens"]) for item in group
                    )
                    generation_seconds += sum(
                        float(item["generation_seconds"]) for item in group
                    )

                for row, generations in zip(
                    batch_rows, grouped_generations, strict=True
                ):
                    current_id = row["id"]
                    failed_stage = "verification"
                    verifications: list[dict[str, Any]] = []
                    sample_entries: list[dict[str, Any]] = []
                    try:
                        for generation in generations:
                            verified = verify_response(
                                generation["generated_text"],
                                row["answer"],
                                config=verifier_config,
                                truncated=generation["truncated"],
                            )
                            verified_dict = asdict(verified)
                            verifications.append(verified_dict)
                            sample_entries.append(
                                {
                                    "generation": generation,
                                    "verification": verified_dict,
                                }
                            )
                    except Exception as error:
                        partial_record = {
                            "id": row["id"],
                            "question": row["question"],
                            "reference_solution": row["answer"],
                            "status": "verification_failed",
                            "error": str(error),
                            "generations": generations,
                        }
                        stream.write(
                            json.dumps(partial_record, ensure_ascii=False) + "\n"
                        )
                        stream.flush()
                        raise

                    group_summary = summarize_question_group(
                        row["id"],
                        generations,
                        verifications,
                        k_values=config.k_values,
                    )
                    group_record = {
                        "id": row["id"],
                        "question": row["question"],
                        "reference_solution": row["answer"],
                        "summary": group_summary,
                        "samples": sample_entries,
                    }
                    stream.write(json.dumps(group_record, ensure_ascii=False) + "\n")
                    stream.flush()

                    question_summaries.append(group_summary)
                    completed_examples += 1
                    for outcome_name, outcome_count in group_summary[
                        "outcome_counts"
                    ].items():
                        outcomes[outcome_name] += outcome_count

                    if tracker is not None:
                        failed_stage = "tracking_log"
                        tracker.log_sampling_evaluation(
                            group_record, step=completed_examples
                        )

        summary["sampling_metrics"] = aggregate_sampling_metrics(
            question_summaries,
            num_samples=config.num_samples,
            k_values=config.k_values,
        )
        difficulty_payload = {
            "schema_version": 1,
            "stage": stage,
            "algorithm": algorithm,
            "provisional": subset,
            "model_id": model_manifest["model_id"],
            "revision": model_manifest["revision"],
            "initial_revision": summary["initial_revision"],
            "validation_sha256": summary["validation_sha256"],
            "seed": config.seed,
            "num_samples": config.num_samples,
            "temperature": config.temperature,
            "top_p": config.top_p,
            "top_k": config.top_k,
            "thresholds": {
                "hard": "pass_rate <= 0.25",
                "medium": "0.25 < pass_rate < 0.75",
                "easy": "pass_rate >= 0.75",
            },
            "questions": [
                {
                    "id": item["id"],
                    "correct_count": item["correct_count"],
                    "num_samples": item["num_samples"],
                    "pass_rate": item["pass_rate"],
                    "difficulty": item["difficulty"],
                    "group_type": item["group_type"],
                }
                for item in question_summaries
            ],
        }
        difficulty_path.write_text(
            json.dumps(difficulty_payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        summary["status"] = "completed"
        summary["peak_memory_allocated_bytes"] = torch.cuda.max_memory_allocated()
        summary["peak_memory_reserved_bytes"] = torch.cuda.max_memory_reserved()
    except BaseException as error:
        summary.update(
            status="failed",
            failed_stage=failed_stage,
            failed_example_id=current_id,
            error_type=type(error).__name__,
            error=str(error),
        )
        raise
    finally:
        unknown_cost = attempted_generations - successful_generations
        summary.update(
            completed_examples=completed_examples,
            attempted_generations=attempted_generations,
            successful_generations=successful_generations,
            generated_tokens_total=generated_tokens if unknown_cost == 0 else None,
            generation_seconds_total=generation_seconds if unknown_cost == 0 else None,
            known_generated_tokens_total=generated_tokens,
            known_generation_seconds_total=generation_seconds,
            unknown_generation_cost_calls=unknown_cost,
            cost_incomplete=unknown_cost > 0,
            outcome_counts=dict(outcomes),
            mean_generated_tokens=(
                generated_tokens / successful_generations
                if successful_generations
                else None
            ),
            elapsed_seconds=perf_counter() - started,
        )
        report_path = write_report(summary, run_dir)
        if tracker is not None:
            tracker.run.summary.update(
                {
                    "provenance/source_summary_sha256": sha256_file(report_path),
                    "provenance/source_groups_sha256": sha256_file(groups_path)
                    if groups_path.exists()
                    else None,
                    "provenance/source_difficulty_sha256": sha256_file(difficulty_path)
                    if difficulty_path.exists()
                    else None,
                }
            )
            tracker.finish_sampling(
                summary,
                groups_path if groups_path.exists() else None,
                difficulty_path if difficulty_path.exists() else None,
            )
            if summary["status"] == "completed" and config.report_root is not None:
                record_local_sampling_stage(
                    summary_path=report_path,
                    groups_path=groups_path,
                    difficulty_path=difficulty_path,
                    summary=summary,
                    report_root=config.report_root,
                    stage=stage,
                    algorithm=algorithm,
                    run_id=tracker.run.id,
                    run_name=tracker.name,
                    forge_url=tracker.url,
                    project_root=Path(__file__).resolve().parents[2],
                )
    return summary
