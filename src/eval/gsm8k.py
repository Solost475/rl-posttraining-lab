import hashlib
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter
from typing import Any

import torch
import yaml

from rewards import verifier as verifier_module
from rewards.verifier import load_verifier_config, verify_response
from rollout import hf_backend
from rollout.hf_backend import generate_once, load_initial

OUTCOMES = ("correct", "incorrect", "format_failure", "parse_failure", "truncated")


@dataclass(frozen=True)
class EvaluationConfig:
    path: Path
    data_manifest: Path
    model_manifest: Path
    verifier_config: Path
    review_cases: Path
    seed: int
    max_new_tokens: int
    prompt_template: str
    tracking_config: Path | None = None
    report_root: Path | None = None
    stage: str = "E0.4"
    algorithm: str = "Initial"
    checkpoint_manifest: Path | None = None
    compute_validation_loss: bool = False


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_evaluation_config(path: Path) -> EvaluationConfig:
    path = path.expanduser().resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    template = raw["prompt_template"]
    if not isinstance(template, str) or template.count("{question}") != 1:
        raise ValueError("prompt_template must contain exactly one {question}")
    if type(raw["max_new_tokens"]) is not int or raw["max_new_tokens"] < 1:
        raise ValueError("max_new_tokens must be a positive integer")
    if type(raw["seed"]) is not int:
        raise ValueError("seed must be an integer")
    if type(raw.get("compute_validation_loss", False)) is not bool:
        raise ValueError("compute_validation_loss must be a literal boolean")
    return EvaluationConfig(
        path=path,
        data_manifest=(path.parent / raw["data_manifest"]).resolve(),
        model_manifest=(path.parent / raw["model_manifest"]).resolve(),
        verifier_config=(path.parent / raw["verifier_config"]).resolve(),
        review_cases=(path.parent / raw["review_cases"]).resolve(),
        seed=raw["seed"],
        max_new_tokens=raw["max_new_tokens"],
        prompt_template=template,
        tracking_config=(path.parent / raw["tracking_config"]).resolve()
        if raw.get("tracking_config")
        else None,
        report_root=(path.parent / raw["report_root"]).resolve()
        if raw.get("report_root")
        else None,
        stage=raw.get("stage", "E0.4"),
        algorithm=raw.get("algorithm", "Initial"),
        checkpoint_manifest=(path.parent / raw["checkpoint_manifest"]).resolve()
        if raw.get("checkpoint_manifest")
        else None,
        compute_validation_loss=raw.get("compute_validation_loss", False),
    )


def load_validation(manifest_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifest_path = manifest_path.resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    source = manifest["source"]
    # 固定为 train 中留出的 validation，不提供切换到最终 test 的参数。
    if manifest.get("mode") != "full":
        raise ValueError("Evaluation requires a full prepared-data manifest")
    if (
        source.get("dataset_id") != "openai/gsm8k"
        or source.get("dataset_config") != "main"
    ):
        raise ValueError("Validation must originate from GSM8K main training data")
    if not re.fullmatch(r"main/train-\d{5}-of-\d{5}\.parquet", source.get("file", "")):
        raise ValueError("Test data cannot be selected for validation evaluation")
    if not re.fullmatch(r"[0-9a-f]{40}", source.get("revision", "")):
        raise ValueError("Data source must use an exact commit revision")
    entry = manifest["splits"]["validation"]
    if entry.get("file") != "validation.jsonl":
        raise ValueError("Only validation.jsonl may be evaluated")
    directory = (manifest_path.parent / manifest["artifact_directory"]).resolve()
    data_path = (directory / entry["file"]).resolve()
    if data_path.parent != directory or data_path.name != "validation.jsonl":
        raise ValueError("Validation file must remain inside its artifact directory")
    if sha256_file(data_path) != entry["sha256"]:
        raise ValueError("Validation file SHA-256 does not match its manifest")

    # JSON 字符串内允许 Unicode 分隔符，必须按文件物理行读取 JSONL。
    with data_path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    actual_ids = [row["id"] for row in rows]
    expected_ids = entry["source_ids"]
    train_ids = manifest["splits"]["train"]["source_ids"]
    if len(rows) != manifest["counts"]["validation"] or not rows:
        raise ValueError("Validation row count does not match its manifest")
    if actual_ids != expected_ids or len(set(actual_ids)) != len(actual_ids):
        raise ValueError("Validation membership or uniqueness check failed")
    if (
        len(set(train_ids)) != len(train_ids)
        or len(train_ids) != manifest["counts"]["train"]
    ):
        raise ValueError("Training membership metadata is inconsistent")
    if set(actual_ids) & set(train_ids):
        raise ValueError("Training and validation IDs overlap")
    for row in rows:
        if not isinstance(row["id"], str) or not re.fullmatch(
            r"gsm8k-train-\d{5}", row["id"]
        ):
            raise ValueError("Only original GSM8K training IDs are allowed")
        if not isinstance(row.get("question"), str) or not row["question"].strip():
            raise ValueError("Validation question is missing")
        if not isinstance(row.get("answer"), str) or not row["answer"].strip():
            raise ValueError("Validation reference solution is missing")
    return manifest, rows


def manual_review_count(path: Path) -> int:
    cases = json.loads(path.read_text(encoding="utf-8"))["cases"]
    if len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Review cases must have unique IDs")
    if any(type(case["manually_checked"]) is not bool for case in cases):
        raise ValueError("Manual review flags must be literal booleans")
    return sum(case["manually_checked"] for case in cases)


def render_prompt(template: str, question: str) -> str:
    # 只替换题目占位符，保留 LaTex 的 \boxed{} 花括号。
    return template.replace("{question}", question)


def _read_model_manifest(path: Path) -> dict[str, Any]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("model_id") != "Qwen/Qwen2.5-0.5B-Instruct":
        raise ValueError("Evaluation requires the shared Qwen2.5-0.5B-Instruct Initial")
    if not re.fullmatch(r"[0-9a-f]{40}", manifest.get("revision", "")):
        raise ValueError("Initial must use an exact model commit")
    if not Path(manifest["local_path"]).expanduser().resolve().is_dir():
        raise FileNotFoundError("Local Initial directory is missing")
    return manifest


def _fingerprints(
    config: EvaluationConfig, absolute_tolerance: str, *, count: int, subset: bool
) -> dict[str, str]:
    files = {
        "evaluation_config": config.path,
        "data_manifest": config.data_manifest,
        "model_manifest": config.model_manifest,
        "verifier_config": config.verifier_config,
        "review_cases": config.review_cases,
        "evaluator_implementation": Path(__file__),
        "backend_implementation": Path(hf_backend.__file__),
        "verifier_implementation": Path(verifier_module.__file__),
    }
    if config.tracking_config is not None:
        files["tracking_config"] = config.tracking_config
    if config.compute_validation_loss:
        files["validation_metrics_implementation"] = (
            Path(__file__).resolve().parents[1] / "monitor" / "sft_metrics.py"
        )
        files["validation_format_implementation"] = (
            Path(__file__).resolve().parents[1] / "algos" / "sft_data.py"
        )
    if config.checkpoint_manifest is not None:
        files["checkpoint_loader_implementation"] = (
            Path(__file__).resolve().parents[1] / "rollout" / "checkpoints.py"
        )
    fingerprints = {name: sha256_file(path) for name, path in files.items()}
    parameters = {
        "seed": config.seed,
        "max_new_tokens": config.max_new_tokens,
        "prompt_template": config.prompt_template,
        "absolute_tolerance": absolute_tolerance,
        "requested_examples": count,
        "provisional": subset,
        "do_sample": False,
    }
    fingerprints["protocol_parameters"] = hashlib.sha256(
        json.dumps(parameters, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return fingerprints


def evaluate_validation(
    config: EvaluationConfig, output_root: Path, *, limit: int | None = None
) -> dict[str, Any]:
    from monitor.reporting import build_report, write_report

    data_manifest, validation = load_validation(config.data_manifest)
    count = len(validation) if limit is None else limit
    if type(count) is not int or count < 1 or count > len(validation):
        raise ValueError(
            "limit must be positive and no larger than the validation split"
        )
    subset = count < len(validation)
    review_count = manual_review_count(config.review_cases)
    if not subset and review_count < 20:
        raise ValueError(
            "Full validation requires at least 20 manually checked verifier cases"
        )
    verifier_config = load_verifier_config(config.verifier_config)
    if config.checkpoint_manifest is not None:
        from rollout.checkpoints import read_checkpoint

        model_manifest = read_checkpoint(
            config.checkpoint_manifest, config.model_manifest
        )
        ancestry = model_manifest["provenance"]
        if (
            ancestry["validation_sha256"]
            != data_manifest["splits"]["validation"]["sha256"]
            or ancestry["prompt_template"] != config.prompt_template
        ):
            raise ValueError(
                "Checkpoint validation membership/prompt differs from this protocol"
            )
    else:
        model_manifest = _read_model_manifest(config.model_manifest)
    algorithm = model_manifest.get("algorithm", config.algorithm)
    stage = model_manifest.get("stage", config.stage)
    fingerprints = _fingerprints(
        config, str(verifier_config.absolute_tolerance), count=count, subset=subset
    )

    if config.checkpoint_manifest is not None:
        fingerprints["checkpoint_manifest"] = model_manifest[
            "checkpoint_manifest_sha256"
        ]
    # 所有文件、划分和人工核对门槛都在加载 GPU 模型前检查。
    output_root.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix="gsm8k-validation-", dir=output_root))
    sample_path = run_dir / "samples.jsonl"
    summary: dict[str, Any] = {
        "mode": "validation_subset" if subset else "validation",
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
            "max_new_tokens": config.max_new_tokens,
            "prompt_template": config.prompt_template,
            "absolute_tolerance": str(verifier_config.absolute_tolerance),
            "do_sample": False,
        },
        "samples_file": sample_path.name,
        "run_directory": str(run_dir),
        "cost_scope": "all_successfully_returned_generations_including_unscored_responses",
        "timing_scope": "elapsed_includes_optional_tracking_setup_and_logging_excludes_final_cloud_sync",
    }
    outcomes = Counter({outcome: 0 for outcome in OUTCOMES})
    successful_generations = 0
    completed_examples = 0
    generated_tokens = 0
    generation_seconds = 0.0
    attempted_generations = 0
    failed_stage = "model_load"
    current_id = None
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
                    dataset=f"gsm8k-val{count}" + ("-subset" if subset else ""),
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
                    notes="Live validation evaluation. Local per-example records are authoritative; provisional subsets are not full baselines.",
                )
                summary["tracking_setup_seconds"] = perf_counter() - tracking_started
                summary["forge_run_id"] = tracker.run.id
                summary["forge_run_url"] = tracker.url
            failed_stage = "model_load"
        torch.manual_seed(config.seed)
        if config.checkpoint_manifest is not None:
            from rollout.checkpoints import load_checkpoint

            manifest, tokenizer, model = load_checkpoint(
                config.checkpoint_manifest, config.model_manifest
            )
        else:
            manifest, tokenizer, model = load_initial(config.model_manifest)
        summary.update(build_report(manifest, tokenizer, model, mode=summary["mode"]))
        if config.compute_validation_loss:
            from algos.sft_data import encode_training_examples
            from monitor.sft_metrics import teacher_forced_validation

            failed_stage = "validation_loss"
            examples, audit = encode_training_examples(
                validation[:count],
                tokenizer,
                prompt_template=config.prompt_template,
                max_sequence_length=1024,
            )
            if not all(item["included"] for item in audit):
                raise ValueError("Validation loss cannot silently exclude long targets")
            pad_id = (
                tokenizer.pad_token_id
                if tokenizer.pad_token_id is not None
                else tokenizer.eos_token_id
            )
            summary.update(
                validation_input_tokens_forward=0,
                validation_supervised_tokens_forward=0,
                validation_examples_forward=0,
            )

            def record_validation_forward(inputs: int, targets: int) -> None:
                summary["validation_input_tokens_forward"] += inputs
                summary["validation_supervised_tokens_forward"] += targets
                summary["validation_examples_forward"] += 1

            summary["validation_loss"] = teacher_forced_validation(
                model, examples, pad_id, on_forward=record_validation_forward
            )
            summary["validation_loss_precision"] = "bf16_weights_bf16_autocast_cuda"
        with sample_path.open("x", encoding="utf-8", newline="\n") as stream:
            for row in validation[:count]:
                current_id = row["id"]
                failed_stage = "generation"
                attempted_generations += 1
                generation = generate_once(
                    tokenizer,
                    model,
                    render_prompt(config.prompt_template, row["question"]),
                    config.max_new_tokens,
                )
                # 先记完整生成成本；即使随后评分失败也不能丢掉这次回答。
                successful_generations += 1
                generated_tokens += generation["generated_tokens"]
                generation_seconds += generation["generation_seconds"]
                record = {
                    "id": row["id"],
                    "question": row["question"],
                    "reference_solution": row["answer"],
                    "generation": generation,
                }
                failed_stage = "verification"
                try:
                    verified = verify_response(
                        generation["generated_text"],
                        row["answer"],
                        config=verifier_config,
                        truncated=generation["truncated"],
                    )
                except Exception as error:
                    record.update(status="verification_failed", error=str(error))
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                    stream.flush()
                    raise
                record["verification"] = asdict(verified)
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()
                completed_examples += 1
                outcomes[verified.outcome] += 1
                if tracker is not None:
                    failed_stage = "tracking_log"
                    tracker.log_evaluation(record, step=completed_examples)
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
        # 失败时只报告已知成本，失败生成的未知 token/耗时不伪装成零。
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
            cost_incomplete=unknown_cost > 0
            or (summary["status"] == "failed" and failed_stage == "validation_loss"),
            outcome_counts=dict(outcomes),
            mean_generated_tokens=(
                generated_tokens / successful_generations
                if successful_generations
                else None
            ),
            greedy_accuracy=(
                outcomes["correct"] / completed_examples
                if summary["status"] == "completed"
                else None
            ),
            elapsed_seconds=perf_counter() - started,
        )
        report_path = write_report(summary, run_dir)
        if tracker is not None:
            from monitor.experiments import load_evaluation_record, record_local_stage

            record = (
                load_evaluation_record(report_path)
                if summary["status"] == "completed"
                else None
            )
            tracker.run.summary.update(
                {
                    "provenance/source_summary_sha256": sha256_file(report_path),
                    "provenance/source_samples_sha256": sha256_file(sample_path)
                    if sample_path.exists()
                    else None,
                }
            )
            tracker.finish(
                summary,
                sample_path if sample_path.exists() else None,
                record.statistics if record else None,
            )
            if record is not None and config.report_root is not None:
                record_local_stage(
                    record,
                    report_root=config.report_root,
                    stage=stage,
                    algorithm=algorithm,
                    run_id=tracker.run.id,
                    run_name=tracker.name,
                    forge_url=tracker.url,
                    project_root=Path(__file__).resolve().parents[2],
                )
    return summary
