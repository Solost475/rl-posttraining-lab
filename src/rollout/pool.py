"""训练集共享离线采样池生成（支持断点续采，完整记录生成与后续筛选丢弃成本）。"""

import hashlib
import json
import math
import warnings
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter
from typing import Any

import torch
import yaml

from algos.sft_data import load_training_split
from eval import pass_at_k as pass_k_module
from eval.gsm8k import (
    OUTCOMES,
    EvaluationConfig,
    load_evaluation_config,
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
class RolloutPoolConfig:
    path: Path
    base_evaluation: EvaluationConfig
    tracking_config: Path | None
    stage: str
    seed: int
    num_samples: int
    batch_size: int
    temperature: float
    top_p: float
    top_k: int
    k_values: list[int]


def load_rollout_pool_config(path: Path) -> RolloutPoolConfig:
    path = path.expanduser().resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    base = load_evaluation_config((path.parent / raw["evaluation_config"]).resolve())

    seed = raw.get("seed", base.seed)
    num_samples = raw["num_samples"]
    batch_size = raw.get("batch_size", 16)
    temperature = raw.get("temperature", 0.8)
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
    return RolloutPoolConfig(
        path=path,
        base_evaluation=base,
        tracking_config=tracking_config,
        stage=raw.get("stage", "E1"),
        seed=seed,
        num_samples=num_samples,
        batch_size=batch_size,
        temperature=float(temperature),
        top_p=float(top_p),
        top_k=top_k,
        k_values=k_values,
    )


def _pool_fingerprints(
    config: RolloutPoolConfig,
    absolute_tolerance: str,
    *,
    count: int,
    subset: bool,
) -> dict[str, str]:
    base = config.base_evaluation
    files = {
        "pool_config": config.path,
        "evaluation_config": base.path,
        "data_manifest": base.data_manifest,
        "model_manifest": base.model_manifest,
        "verifier_config": base.verifier_config,
        "pool_implementation": Path(__file__),
        "pass_at_k_implementation": Path(pass_k_module.__file__),
        "backend_implementation": Path(hf_backend.__file__),
        "verifier_implementation": Path(verifier_module.__file__),
    }
    fingerprints = {name: sha256_file(path) for name, path in files.items()}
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
    }
    fingerprints["protocol_parameters"] = hashlib.sha256(
        json.dumps(parameters, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return fingerprints


def _load_existing_pool_progress(
    pool_path: Path, expected_num_samples: int
) -> tuple[set[str], list[dict[str, Any]], Counter[str], int, float]:
    """从已有 pool.jsonl 恢复已完成题目与累计成本；忽略崩溃留下的残缺末行并原位截齐。"""
    completed_ids: set[str] = set()
    summaries: list[dict[str, Any]] = []
    outcomes: Counter[str] = Counter({name: 0 for name in OUTCOMES})
    generated_tokens = 0
    generation_seconds = 0.0

    if not pool_path.exists():
        return completed_ids, summaries, outcomes, generated_tokens, generation_seconds

    valid_lines: list[bytes] = []
    truncated = False
    with pool_path.open("rb") as stream:
        for raw_line in stream:
            if not raw_line.endswith(b"\n"):
                # 进程若在写末行中途中断，仅丢弃该未闭合残行，已落盘完整行全部保留。
                truncated = True
                break
            record = json.loads(raw_line.decode("utf-8"))
            if "summary" not in record or record.get("status") == "verification_failed":
                raise ValueError(
                    "Cannot resume from a pool containing verification_failed records"
                )
            qid = record["id"]
            if qid in completed_ids:
                raise ValueError(f"Duplicate question ID in rollout pool: {qid}")
            group_summary = record["summary"]
            if group_summary["num_samples"] != expected_num_samples:
                raise ValueError(
                    "Existing pool num_samples does not match configuration"
                )
            completed_ids.add(qid)
            summaries.append(group_summary)
            generated_tokens += int(group_summary["generated_tokens_total"])
            generation_seconds += float(group_summary["generation_seconds_total"])
            for name in OUTCOMES:
                outcomes[name] += int(group_summary["outcome_counts"][name])
            valid_lines.append(raw_line)

    if truncated:
        pool_path.write_bytes(b"".join(valid_lines))
    return completed_ids, summaries, outcomes, generated_tokens, generation_seconds


def build_rollout_pool(
    config: RolloutPoolConfig,
    output_root: Path,
    *,
    limit: int | None = None,
    resume_dir: Path | None = None,
) -> dict[str, Any]:
    """生成训练集离线采样池，同时供 RSFT、DPO 与 RSFT-Matched 复用。"""
    from monitor.reporting import build_report

    base = config.base_evaluation
    data_manifest, train_rows = load_training_split(base.data_manifest)
    count = len(train_rows) if limit is None else limit
    if type(count) is not int or count < 1 or count > len(train_rows):
        raise ValueError("limit must be positive and no larger than the training split")
    subset = count < len(train_rows)
    verifier_config = load_verifier_config(base.verifier_config)
    initial_manifest = read_initial_manifest(base.model_manifest)
    fingerprints = _pool_fingerprints(
        config, str(verifier_config.absolute_tolerance), count=count, subset=subset
    )

    if resume_dir is not None:
        run_dir = resume_dir.expanduser().resolve()
        if not run_dir.is_dir():
            raise FileNotFoundError(f"Resume directory does not exist: {run_dir}")
        identity_path = run_dir / "pool_identity.json"
        if not identity_path.is_file():
            raise ValueError("Resume directory has no pool_identity.json")
        saved_identity = json.loads(identity_path.read_text(encoding="utf-8"))
        if (
            saved_identity.get("protocol_parameters")
            != fingerprints["protocol_parameters"]
            or saved_identity.get("train_sha256")
            != data_manifest["splits"]["train"]["sha256"]
            or saved_identity.get("initial_revision") != initial_manifest["revision"]
        ):
            raise ValueError("Resume directory protocol/data/model does not match")
    else:
        output_root.mkdir(parents=True, exist_ok=True)
        run_dir = Path(mkdtemp(prefix="gsm8k-rollout-pool-", dir=output_root))
        (run_dir / "pool_identity.json").write_text(
            json.dumps(
                {
                    "protocol_parameters": fingerprints["protocol_parameters"],
                    "train_sha256": data_manifest["splits"]["train"]["sha256"],
                    "initial_revision": initial_manifest["revision"],
                    "requested_examples": count,
                    "num_samples": config.num_samples,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    pool_path = run_dir / "pool.jsonl"
    progress_path = run_dir / "progress.json"
    summary_path = run_dir / "pool_summary.json"
    if summary_path.exists():
        existing_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if existing_summary.get("status") == "completed":
            return existing_summary

    (
        completed_ids,
        question_summaries,
        outcomes,
        generated_tokens,
        generation_seconds,
    ) = _load_existing_pool_progress(pool_path, config.num_samples)

    selected_rows = train_rows[:count]
    remaining_rows = [row for row in selected_rows if row["id"] not in completed_ids]

    mode = "rollout_pool_subset" if subset else "rollout_pool"
    summary: dict[str, Any] = {
        "mode": mode,
        "stage": config.stage,
        "algorithm": "Initial",
        "status": "running",
        "provisional": subset,
        "requested_examples": count,
        "train_total": len(train_rows),
        "resumed_examples": len(completed_ids),
        "model_id": initial_manifest["model_id"],
        "revision": initial_manifest["revision"],
        "initial_revision": initial_manifest["revision"],
        "data_source": data_manifest["source"],
        "train_sha256": data_manifest["splits"]["train"]["sha256"],
        "validation_sha256": data_manifest["splits"]["validation"]["sha256"],
        "fingerprints": fingerprints,
        "rollout_parameters": {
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
        "pool_file": pool_path.name,
        "run_directory": str(run_dir),
        "cost_scope": "all_successfully_returned_generations_across_sessions_including_discarded_samples",
    }

    attempted_generations = len(completed_ids) * config.num_samples
    successful_generations = len(completed_ids) * config.num_samples
    completed_examples = len(completed_ids)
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
                tracker = ForgeRun(
                    tracking,
                    stage=config.stage,
                    algorithm="Initial",
                    job_type="rollout",
                    dataset=(
                        f"gsm8k-train{count}-n{config.num_samples}"
                        + ("-subset" if subset else "")
                    ),
                    run_id=None,
                    run_config={
                        "evaluation_seed": config.seed,
                        "provisional": subset,
                        "resumed_examples": len(completed_ids),
                        "model_id": initial_manifest["model_id"],
                        "model_revision": initial_manifest["revision"],
                        "rollout_parameters": summary["rollout_parameters"],
                        "fingerprints": fingerprints,
                    },
                    output_dir=run_dir / "forge",
                    notes="Offline training rollout pool shared by RSFT, DPO, and RSFT-Matched.",
                )
                summary["forge_run_id"] = tracker.run.id
                summary["forge_run_url"] = tracker.url
            failed_stage = "model_load"

        torch.manual_seed(config.seed + len(completed_ids))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(config.seed + len(completed_ids))

        manifest, tokenizer, model = load_initial(base.model_manifest)
        summary.update(build_report(manifest, tokenizer, model, mode=mode))

        with pool_path.open("a", encoding="utf-8", newline="\n") as stream:
            for offset in range(0, len(remaining_rows), config.batch_size):
                batch_rows = remaining_rows[offset : offset + config.batch_size]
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
                    question_summaries.append(group_summary)
                    completed_examples += 1
                    for outcome_name, outcome_count in group_summary[
                        "outcome_counts"
                    ].items():
                        outcomes[outcome_name] += outcome_count
                stream.flush()

                positive_so_far = sum(
                    1 for item in question_summaries if item["correct_count"] >= 1
                )
                mixed_so_far = sum(
                    1 for item in question_summaries if item["group_type"] == "mixed"
                )
                progress_snapshot = {
                    "completed_examples": completed_examples,
                    "requested_examples": count,
                    "generated_tokens_total": generated_tokens,
                    "generation_seconds_total": generation_seconds,
                    "tokens_per_second": (
                        generated_tokens / generation_seconds
                        if generation_seconds > 0
                        else 0.0
                    ),
                    "sample_accuracy": (
                        outcomes["correct"] / successful_generations
                        if successful_generations
                        else 0.0
                    ),
                    "positive_coverage_rate": positive_so_far / completed_examples,
                    "mixed_group_rate": mixed_so_far / completed_examples,
                }
                progress_path.write_text(
                    json.dumps(progress_snapshot, indent=2) + "\n", encoding="utf-8"
                )
                if tracker is not None:
                    failed_stage = "tracking_log"
                    tracker.log_metrics(
                        {
                            "rollout/completed_examples": completed_examples,
                            "rollout/sample_accuracy": progress_snapshot[
                                "sample_accuracy"
                            ],
                            "rollout/positive_coverage_rate": progress_snapshot[
                                "positive_coverage_rate"
                            ],
                            "rollout/mixed_group_rate": progress_snapshot[
                                "mixed_group_rate"
                            ],
                            "rollout/tokens_per_second": progress_snapshot[
                                "tokens_per_second"
                            ],
                            "cost/generated_tokens": generated_tokens,
                            "cost/generation_seconds": generation_seconds,
                        },
                        step=completed_examples,
                    )

        # 按原始训练集顺序对齐汇总（断点续采也保持确定性顺序）。
        summary_by_id = {item["id"]: item for item in question_summaries}
        ordered_summaries = [summary_by_id[row["id"]] for row in selected_rows]
        summary["sampling_metrics"] = aggregate_sampling_metrics(
            ordered_summaries,
            num_samples=config.num_samples,
            k_values=config.k_values,
        )
        summary["pool_sha256"] = sha256_file(pool_path)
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
            session_elapsed_seconds=perf_counter() - started,
        )
        target = (
            summary_path
            if summary["status"] == "completed"
            else run_dir / f"pool_failed_{int(perf_counter() * 1000)}.json"
        )
        target.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        if tracker is not None:
            try:
                if summary["status"] == "completed":
                    metrics = summary["sampling_metrics"]
                    tracker.run.summary.update(
                        {
                            "rollout/examples_completed": completed_examples,
                            "rollout/num_samples_per_example": config.num_samples,
                            "rollout/sample_accuracy": metrics["mean_sample_accuracy"],
                            "rollout/positive_coverage_fraction": metrics[
                                "positive_coverage_fraction"
                            ],
                            "rollout/effective_group_fraction": metrics[
                                "effective_group_fraction"
                            ],
                            "rollout/zero_variance_group_fraction": metrics[
                                "zero_variance_group_fraction"
                            ],
                            "cost/generated_tokens_total": summary[
                                "generated_tokens_total"
                            ],
                            "cost/generation_seconds_total": summary[
                                "generation_seconds_total"
                            ],
                            "provenance/pool_sha256": summary["pool_sha256"],
                            "provenance/execution_status": "completed",
                            "provenance/provisional": subset,
                        }
                    )
                tracker.close(exit_code=0 if summary["status"] == "completed" else 1)
            except Exception:  # noqa: BLE001 - 云端收尾波动不能覆盖已完成的本地采样池产物。
                warnings.warn(
                    "Forge rollout close failed; local rollout pool is preserved",
                    stacklevel=2,
                )
        print("Rollout pool report:", target)
    return summary
