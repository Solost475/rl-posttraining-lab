"""E6 最终封存盲测评测模块（GSM8K test 1,319 题 + 跨域 MATH-500）。

设计约束：
1. 必须显式传入 ``allow_final=True``（由 CLI ``--final`` 提供），否则直接拒绝读取封存测试集。
2. 不改动冻结验证集模块 ``src/eval/gsm8k.py`` 与 ``reports/runs/``；
   最终测试集登记文件写入独立的 ``reports/final_runs/<benchmark>/<slug>.yaml``。
3. 使用批量左填充贪心解码 ``generate_grouped(..., do_sample=False, num_samples=1)`` 加速吞吐，
   并在摘要、登记文件与 Forge 配置中显式记录 ``batch_size`` 与协议指纹，确保 10 组模型
   在完全一致的批量贪心协议下 100% 公平可比（不把 batched greedy 伪装成 batch_size=1）。
4. 完整校验测试集 manifest SHA-256 与每个 checkpoint 的血统及权重文件 SHA-256；
   每条样本的原始回答、评分、token 数与分摊耗时实时落盘到 ``samples.jsonl``。
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import random
import re
import warnings
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter
from typing import Any, Literal

import torch
import transformers
import yaml

from eval.gsm8k import OUTCOMES, manual_review_count, render_prompt, sha256_file
from monitor.experiments import load_evaluation_record, wilson_interval
from monitor.plots import METHOD_ORDER
from rewards import math_verifier as math_verifier_module
from rewards import verifier as verifier_module
from rewards.math_verifier import verify_math_response
from rewards.verifier import (
    VerificationResult,
    load_verifier_config,
    verify_response,
)
from rollout import hf_backend
from rollout.checkpoints import load_checkpoint, read_checkpoint
from rollout.hf_backend import generate_grouped, load_initial, read_initial_manifest

VerifierKind = Literal["gsm8k_rational", "math500_symbolic"]
VALID_VERIFIER_KINDS = frozenset({"gsm8k_rational", "math500_symbolic"})
VALID_BENCHMARKS = frozenset({"gsm8k_test", "math500_test"})


@dataclass(frozen=True)
class FinalEvalConfig:
    path: Path
    benchmark: str
    verifier_kind: VerifierKind
    data_manifest: Path
    model_manifest: Path
    verifier_config: Path
    review_cases: Path
    seed: int
    batch_size: int
    max_new_tokens: int
    prompt_template: str
    tracking_config: Path | None = None
    report_root: Path | None = None
    stage: str = "E6"

    def __post_init__(self) -> None:
        if self.benchmark not in VALID_BENCHMARKS:
            raise ValueError(f"Unsupported benchmark: {self.benchmark!r}")
        if self.verifier_kind not in VALID_VERIFIER_KINDS:
            raise ValueError(f"Unsupported verifier_kind: {self.verifier_kind!r}")
        if type(self.batch_size) is not int or self.batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if type(self.max_new_tokens) is not int or self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        if type(self.seed) is not int:
            raise ValueError("seed must be an integer")
        if (
            not isinstance(self.prompt_template, str)
            or self.prompt_template.count("{question}") != 1
        ):
            raise ValueError("prompt_template must contain exactly one {question}")


@dataclass(frozen=True)
class RegisteredModelTarget:
    algorithm: str
    training_seed: int | None
    source_val_run_id: str
    source_training_run_id: str | None
    checkpoint_manifest: Path | None  # Initial 为 None


def load_final_eval_config(path: Path) -> FinalEvalConfig:
    path = path.expanduser().resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return FinalEvalConfig(
        path=path,
        benchmark=str(raw["benchmark"]),
        verifier_kind=raw["verifier_kind"],
        data_manifest=(path.parent / raw["data_manifest"]).resolve(),
        model_manifest=(path.parent / raw["model_manifest"]).resolve(),
        verifier_config=(path.parent / raw["verifier_config"]).resolve(),
        review_cases=(path.parent / raw["review_cases"]).resolve(),
        seed=raw["seed"],
        batch_size=raw["batch_size"],
        max_new_tokens=raw["max_new_tokens"],
        prompt_template=raw["prompt_template"],
        tracking_config=(
            (path.parent / raw["tracking_config"]).resolve()
            if raw.get("tracking_config")
            else None
        ),
        report_root=(
            (path.parent / raw["report_root"]).resolve()
            if raw.get("report_root")
            else None
        ),
        stage=str(raw.get("stage", "E6")),
    )


def load_sealed_test_split(
    manifest_path: Path,
    *,
    expected_benchmark: str,
    allow_final: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """加载并校验封存的最终测试集 JSONL；缺少 ``allow_final=True`` 时拒绝执行。"""
    if not allow_final:
        raise PermissionError(
            "Sealed final test split cannot be loaded without explicit --final flag"
        )
    manifest_path = manifest_path.resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("mode") != "final_test":
        raise ValueError("Manifest mode must be 'final_test'")
    if manifest.get("benchmark") != expected_benchmark:
        raise ValueError(
            f"Manifest benchmark {manifest.get('benchmark')!r} != {expected_benchmark!r}"
        )
    source = manifest["source"]
    if not re.fullmatch(r"[0-9a-f]{40}", str(source.get("revision", ""))):
        raise ValueError("Test manifest revision must be a 40-char commit SHA")
    entry = manifest["splits"]["test"]
    if entry.get("file") != "test.jsonl":
        raise ValueError("Only test.jsonl may be loaded for final test evaluation")
    directory = (manifest_path.parent / manifest["artifact_directory"]).resolve()
    data_path = (directory / entry["file"]).resolve()
    if data_path.parent != directory or data_path.name != "test.jsonl":
        raise ValueError("Test data file must remain inside its artifact directory")
    if sha256_file(data_path) != entry["sha256"]:
        raise ValueError("Test data SHA-256 does not match its manifest")

    with data_path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    ids = [row["id"] for row in rows]
    if (
        not rows
        or len(rows) != manifest["counts"]["test"]
        or ids != entry["source_ids"]
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("Test membership, uniqueness, or row count mismatch")
    return manifest, rows


def discover_registered_targets(
    report_root: Path, project_root: Path
) -> list[RegisteredModelTarget]:
    """从冻结的验证集注册表 ``reports/runs/*.yaml`` 按标准顺序收集全部正式模型。"""
    order_index = {name: idx for idx, name in enumerate(METHOD_ORDER)}
    targets: list[RegisteredModelTarget] = []
    for path in sorted((report_root / "runs").glob("*.yaml")):
        entry = yaml.safe_load(path.read_text(encoding="utf-8"))
        if entry.get("provisional", False):
            continue
        algo = str(entry["algorithm"])
        val_summary = json.loads(
            (project_root / entry["source"]["summary"]).read_text(encoding="utf-8")
        )
        ckpt_manifest: Path | None = None
        if algo != "Initial":
            local_dir = Path(val_summary["local_path"])
            candidate = local_dir / "checkpoint.json"
            if not candidate.is_file():
                raise FileNotFoundError(
                    f"Missing checkpoint.json for registered {algo}: {candidate}"
                )
            ckpt_manifest = candidate.resolve()
        targets.append(
            RegisteredModelTarget(
                algorithm=algo,
                training_seed=entry.get("training_seed"),
                source_val_run_id=str(entry["id"]),
                source_training_run_id=val_summary.get("source_training_run_id"),
                checkpoint_manifest=ckpt_manifest,
            )
        )
    targets.sort(
        key=lambda t: (
            order_index.get(t.algorithm, len(METHOD_ORDER)),
            t.algorithm,
            t.source_val_run_id,
        )
    )
    return targets


def algorithm_slug(algorithm: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", algorithm.casefold()).strip("_")


def final_registry_path(report_root: Path, benchmark: str, algorithm: str) -> Path:
    return report_root / "final_runs" / benchmark / f"{algorithm_slug(algorithm)}.yaml"


def _protocol_fingerprints(
    config: FinalEvalConfig, tolerance: str, *, count: int, subset: bool
) -> dict[str, str]:
    protocol_blob = json.dumps(
        {
            "benchmark": config.benchmark,
            "verifier_kind": config.verifier_kind,
            "seed": config.seed,
            "batch_size": config.batch_size,
            "max_new_tokens": config.max_new_tokens,
            "do_sample": False,
            "prompt_template": config.prompt_template,
            "absolute_tolerance": tolerance,
            "count": count,
            "subset": subset,
        },
        sort_keys=True,
        ensure_ascii=False,
    ).encode("utf-8")
    return {
        "evaluation_config": sha256_file(config.path),
        "data_manifest": sha256_file(config.data_manifest),
        "model_manifest": sha256_file(config.model_manifest),
        "verifier_config": sha256_file(config.verifier_config),
        "verifier_implementation": sha256_file(Path(verifier_module.__file__)),
        "math_verifier_implementation": sha256_file(
            Path(math_verifier_module.__file__)
        ),
        "evaluator_implementation": sha256_file(Path(__file__)),
        "backend_implementation": sha256_file(Path(hf_backend.__file__)),
        "protocol_parameters": hashlib.sha256(protocol_blob).hexdigest(),
    }


def _compute_stratified_counts(
    samples: list[dict[str, Any]], key: str
) -> dict[str, dict[str, Any]] | None:
    if not samples or key not in samples[0]:
        return None
    totals: Counter[str] = Counter()
    corrects: Counter[str] = Counter()
    truncated: Counter[str] = Counter()
    for sample in samples:
        bucket = str(sample[key])
        totals[bucket] += 1
        outcome = sample["verification"]["outcome"]
        if outcome == "correct":
            corrects[bucket] += 1
        elif outcome == "truncated":
            truncated[bucket] += 1
    out: dict[str, dict[str, Any]] = {}
    for bucket in sorted(totals, key=lambda x: (int(x) if x.isdigit() else 999, x)):
        n = totals[bucket]
        c = corrects[bucket]
        out[bucket] = {
            "examples": n,
            "correct": c,
            "truncated": truncated[bucket],
            "accuracy": c / n if n else 0.0,
            "accuracy_pct": 100.0 * c / n if n else 0.0,
            "accuracy_95pct_wilson": wilson_interval(c, n),
        }
    return out


def _atomic_write_text(path: Path, text: str) -> None:
    """先写同目录临时文件再原子替换，避免进程被强制终止时留下 0 字节残缺文件。"""
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def _write_json(path: Path, payload: Any) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite immutable JSON: {path}")
    _atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def record_final_registry(
    summary_path: Path,
    *,
    report_root: Path,
    project_root: Path,
    forge_run_id: str | None = None,
    forge_url: str | None = None,
    display_label: str | None = None,
) -> Path:
    """将已完成的 E6 最终盲测登记到独立的 ``reports/final_runs/<benchmark>/`` 目录。"""
    record = load_evaluation_record(summary_path)
    summary = record.summary
    benchmark = str(summary["benchmark"])
    algorithm = str(summary["algorithm"])
    effective_label = display_label or summary.get("display_label")
    reg_key = str(effective_label) if effective_label else algorithm
    reg_path = final_registry_path(report_root, benchmark, reg_key)
    reg_path.parent.mkdir(parents=True, exist_ok=True)
    if reg_path.exists():
        existing = yaml.safe_load(reg_path.read_text(encoding="utf-8"))
        if (
            existing["source"]["summary_sha256"] != record.source_sha256
            or existing["source"]["samples_sha256"] != record.samples_sha256
        ):
            raise ValueError(
                f"Refusing to overwrite final registry with different data: {reg_path}"
            )
        if forge_run_id and not existing.get("forge_run_id"):
            existing["forge_run_id"] = forge_run_id
            existing["forge_url"] = forge_url
            _atomic_write_text(
                reg_path,
                yaml.safe_dump(existing, sort_keys=False, allow_unicode=True),
            )
        return reg_path

    entry: dict[str, Any] = {
        "schema_version": 1,
        "id": forge_run_id or f"local-{record.source_sha256[:12]}",
        "forge_run_id": forge_run_id,
        "forge_url": forge_url,
        "name": (
            f"{summary['stage']}-{algorithm}-final-{benchmark}"
            f"-n{summary['completed_examples']}"
            + (
                f"-ts{summary['training_seed']}"
                if summary.get("training_seed") is not None
                else ""
            )
            + f"-es{summary['evaluation_parameters']['seed']}"
        ),
        "stage": summary["stage"],
        "benchmark": benchmark,
        "verifier_kind": summary["verifier_kind"],
        "algorithm": algorithm,
        **({"display_label": str(effective_label)} if effective_label else {}),
        "job_type": "final_eval",
        "evaluation_scope": summary["mode"],
        "provisional": bool(summary["provisional"]),
        "training_seed": summary.get("training_seed"),
        "evaluation_seed": summary["evaluation_parameters"]["seed"],
        "source_training_run_id": summary.get("source_training_run_id"),
        "source_validation_run_id": summary.get("source_validation_run_id"),
        "evaluation_parameters": summary["evaluation_parameters"],
        "protocol_fingerprint": summary["fingerprints"]["protocol_parameters"],
        "source": {
            "summary": os.path.relpath(record.summary_path, project_root),
            "samples": os.path.relpath(record.samples_path, project_root),
            "summary_sha256": record.source_sha256,
            "samples_sha256": record.samples_sha256,
        },
        "model": {
            "id": summary["model_id"],
            "revision": summary["revision"],
            "initial_revision": summary["initial_revision"],
        },
        "statistics": record.statistics,
    }
    if summary.get("by_level"):
        entry["by_level"] = summary["by_level"]
    if summary.get("by_subject"):
        entry["by_subject"] = summary["by_subject"]

    _atomic_write_text(
        reg_path,
        yaml.safe_dump(entry, sort_keys=False, allow_unicode=True),
    )
    return reg_path


def evaluate_final_benchmark(
    config: FinalEvalConfig,
    output_root: Path,
    *,
    allow_final: bool,
    checkpoint_manifest: Path | None = None,
    source_validation_run_id: str | None = None,
    display_label: str | None = None,
    limit: int | None = None,
    track: bool = True,
    project_root: Path | None = None,
    model_loader: Callable[[], tuple[dict[str, Any], Any, Any]] | None = None,
    batch_generator: Callable[[Any, Any, list[str], int], list[list[dict[str, Any]]]]
    | None = None,
) -> dict[str, Any]:
    """在封存最终测试集上对单个冻结模型执行批量左填充贪心评测。"""
    if not allow_final:
        raise PermissionError(
            "Final blind test evaluation requires explicit allow_final=True (--final)"
        )
    root = (
        project_root.resolve()
        if project_root is not None
        else Path(__file__).resolve().parents[2]
    )
    data_manifest, all_rows = load_sealed_test_split(
        config.data_manifest,
        expected_benchmark=config.benchmark,
        allow_final=allow_final,
    )
    count = len(all_rows) if limit is None else limit
    if type(count) is not int or count < 1 or count > len(all_rows):
        raise ValueError("limit must be in [1, len(test_split)]")
    subset = count < len(all_rows)
    rows = all_rows[:count]

    review_count = manual_review_count(config.review_cases)
    if config.verifier_kind == "gsm8k_rational" and not subset and review_count < 20:
        raise ValueError(
            "Full GSM8K final eval requires >= 20 manually checked verifier cases"
        )
    verifier_cfg = load_verifier_config(config.verifier_config)

    if checkpoint_manifest is not None:
        ckpt_meta = read_checkpoint(checkpoint_manifest, config.model_manifest)
        algorithm = str(ckpt_meta["algorithm"])
        training_seed = ckpt_meta["training_seed"]
        model_id = str(ckpt_meta["model_id"])
        revision = str(ckpt_meta["revision"])
        initial_revision = str(ckpt_meta["initial_revision"])
        local_path = str(ckpt_meta["local_path"])
        source_training_run_id = ckpt_meta["provenance"].get("forge_training_run_id")
    else:
        init_meta = read_initial_manifest(config.model_manifest)
        algorithm = "Initial"
        training_seed = None
        model_id = str(init_meta["model_id"])
        revision = str(init_meta["revision"])
        initial_revision = str(init_meta["revision"])
        local_path = str(init_meta["local_path"])
        source_training_run_id = None

    fingerprints = _protocol_fingerprints(
        config,
        str(verifier_cfg.absolute_tolerance),
        count=count,
        subset=subset,
    )
    if checkpoint_manifest is not None:
        fingerprints["checkpoint_manifest"] = revision

    bench_dir = output_root.expanduser().resolve() / config.benchmark
    bench_dir.mkdir(parents=True, exist_ok=True)
    run_dir = Path(
        mkdtemp(
            prefix=f"{config.benchmark}-{algorithm_slug(display_label or algorithm)}-",
            dir=bench_dir,
        )
    )
    samples_path = run_dir / "samples.jsonl"
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    summary_path = run_dir / f"final_test-{timestamp}.json"

    summary: dict[str, Any] = {
        "mode": "final_test_subset" if subset else "final_test",
        "benchmark": config.benchmark,
        "verifier_kind": config.verifier_kind,
        "stage": config.stage,
        "algorithm": algorithm,
        **({"display_label": str(display_label)} if display_label else {}),
        "status": "failed",
        "provisional": subset,
        "requested_examples": count,
        "test_total": len(all_rows),
        "model_id": model_id,
        "revision": revision,
        "initial_revision": initial_revision,
        "training_seed": training_seed,
        "source_training_run_id": source_training_run_id,
        "source_validation_run_id": source_validation_run_id,
        "local_path": local_path,
        "data_source": data_manifest["source"],
        "test_sha256": data_manifest["splits"]["test"]["sha256"],
        "fingerprints": fingerprints,
        "evaluation_parameters": {
            "seed": config.seed,
            "batch_size": config.batch_size,
            "max_new_tokens": config.max_new_tokens,
            "prompt_template": config.prompt_template,
            "absolute_tolerance": str(verifier_cfg.absolute_tolerance),
            "do_sample": False,
            "padding_side": "left",
        },
        "samples_file": "samples.jsonl",
        "run_directory": str(run_dir),
        "cost_scope": "all_successfully_returned_batched_greedy_generations",
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "cuda_runtime": torch.version.cuda,
        "completed_examples": 0,
        "attempted_generations": 0,
        "successful_generations": 0,
        "generated_tokens_total": 0,
        "generation_seconds_total": 0.0,
        "known_generated_tokens_total": 0,
        "known_generation_seconds_total": 0.0,
        "cost_incomplete": False,
        "outcome_counts": {name: 0 for name in OUTCOMES},
        "greedy_accuracy": 0.0,
    }

    started = perf_counter()
    model: Any = None
    tokenizer: Any = None
    samples_written: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()

    try:
        random.seed(config.seed)
        torch.manual_seed(config.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(config.seed)

        if model_loader is not None:
            _, tokenizer, model = model_loader()
        elif checkpoint_manifest is not None:
            _, tokenizer, model = load_checkpoint(
                checkpoint_manifest, config.model_manifest
            )
        else:
            _, tokenizer, model = load_initial(config.model_manifest)

        device = (
            next(model.parameters()).device
            if hasattr(model, "parameters")
            else torch.device("cpu")
        )
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            summary["device_name"] = torch.cuda.get_device_name(device)
            summary["dtype"] = str(next(model.parameters()).dtype)
            summary["parameters"] = sum(p.numel() for p in model.parameters())
        else:
            summary["device_name"] = str(device)

        def _default_generate(
            tok: Any, mdl: Any, prompts: list[str], max_new: int
        ) -> list[list[dict[str, Any]]]:
            return generate_grouped(
                tok,
                mdl,
                prompts,
                max_new_tokens=max_new,
                num_samples=1,
                do_sample=False,
            )

        gen_fn = batch_generator if batch_generator is not None else _default_generate

        with samples_path.open("x", encoding="utf-8") as stream:
            for start in range(0, len(rows), config.batch_size):
                batch = rows[start : start + config.batch_size]
                prompts = [
                    render_prompt(config.prompt_template, str(row["question"]))
                    for row in batch
                ]
                summary["attempted_generations"] += len(batch)
                grouped = gen_fn(tokenizer, model, prompts, config.max_new_tokens)
                if len(grouped) != len(batch):
                    raise RuntimeError(
                        f"Expected {len(batch)} batch outputs, got {len(grouped)}"
                    )
                for row, group in zip(batch, grouped, strict=True):
                    if len(group) != 1:
                        raise RuntimeError("Greedy evaluation expects 1 sample/prompt")
                    gen = group[0]
                    summary["successful_generations"] += 1
                    gen_tokens = int(gen["generated_tokens"])
                    gen_seconds = float(gen["generation_seconds"])
                    summary["generated_tokens_total"] += gen_tokens
                    summary["known_generated_tokens_total"] += gen_tokens
                    summary["generation_seconds_total"] += gen_seconds
                    summary["known_generation_seconds_total"] += gen_seconds

                    ver: VerificationResult
                    if config.verifier_kind == "gsm8k_rational":
                        ver = verify_response(
                            str(gen["generated_text"]),
                            str(row["answer"]),
                            config=verifier_cfg,
                            truncated=bool(gen["truncated"]),
                        )
                    else:
                        ver = verify_math_response(
                            str(gen["generated_text"]),
                            str(row["answer"]),
                            truncated=bool(gen["truncated"]),
                        )

                    counts[ver.outcome] += 1
                    record: dict[str, Any] = {
                        "id": row["id"],
                        "source_index": row["source_index"],
                        "question": row["question"],
                        "reference_answer": row["answer"],
                        "generation": gen,
                        "verification": asdict(ver),
                    }
                    if "level" in row:
                        record["level"] = row["level"]
                    if "subject" in row:
                        record["subject"] = row["subject"]
                    if "unique_id" in row:
                        record["unique_id"] = row["unique_id"]
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                    samples_written.append(record)
                    summary["completed_examples"] += 1
                stream.flush()

        summary["outcome_counts"] = {name: int(counts[name]) for name in OUTCOMES}
        summary["greedy_accuracy"] = counts["correct"] / len(rows)
        summary["mean_generated_tokens"] = summary["generated_tokens_total"] / len(rows)
        by_level = _compute_stratified_counts(samples_written, "level")
        if by_level is not None:
            summary["by_level"] = by_level
        by_subject = _compute_stratified_counts(samples_written, "subject")
        if by_subject is not None:
            summary["by_subject"] = by_subject
        if device.type == "cuda":
            summary["peak_memory_allocated_bytes"] = torch.cuda.max_memory_allocated(
                device
            )
            summary["peak_memory_reserved_bytes"] = torch.cuda.max_memory_reserved(
                device
            )
        summary["status"] = "completed"
    except BaseException as exc:
        summary["status"] = "failed"
        summary["cost_incomplete"] = True
        summary["error_type"] = type(exc).__name__
        summary["error_message"] = str(exc)
        raise
    finally:
        summary["elapsed_seconds"] = perf_counter() - started
        _write_json(summary_path, summary)
        if model is not None:
            del model
        if tokenizer is not None:
            del tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    forge_run_id: str | None = None
    forge_url: str | None = None
    if track and config.tracking_config is not None and not subset:
        try:
            forge_run_id, forge_url = upload_final_eval_to_forge(
                summary_path, tracking_config_path=config.tracking_config
            )
        except Exception as exc:  # noqa: BLE001
            warnings.warn(
                f"Forge upload failed for {config.benchmark}/{algorithm} "
                f"(local record preserved at {summary_path}): {exc}",
                stacklevel=2,
            )

    if config.report_root is not None and not subset:
        reg_path = record_final_registry(
            summary_path,
            report_root=config.report_root,
            project_root=root,
            forge_run_id=forge_run_id,
            forge_url=forge_url,
            display_label=display_label,
        )
        summary["registry_path"] = str(reg_path)

    summary["summary_path"] = str(summary_path)
    summary["forge_run_id"] = forge_run_id
    summary["forge_run_url"] = forge_url
    return summary


def upload_final_eval_to_forge(
    summary_path: Path,
    *,
    tracking_config_path: Path,
) -> tuple[str, str]:
    """将已完成的本地 E6 最终盲测结果无损上传至私有 Forge 项目。"""
    from monitor.forge import ForgeRun, load_forge_config

    record = load_evaluation_record(summary_path)
    summary = record.summary
    tracking = load_forge_config(tracking_config_path)
    if not tracking.enabled:
        raise RuntimeError("Forge tracking is disabled in config")

    algorithm = str(summary["algorithm"])
    display_label = summary.get("display_label")
    benchmark = str(summary["benchmark"])
    run_id = f"final-{record.source_sha256[:16]}"
    dataset_label = (
        f"gsm8k-test{summary['completed_examples']}"
        if benchmark == "gsm8k_test"
        else f"math500-test{summary['completed_examples']}"
    )
    run_cfg = {
        "stage": summary["stage"],
        "benchmark": benchmark,
        "verifier_kind": summary["verifier_kind"],
        "algorithm": algorithm,
        **({"display_label": str(display_label)} if display_label else {}),
        "provisional": bool(summary["provisional"]),
        "training_seed": summary.get("training_seed"),
        "evaluation_seed": summary["evaluation_parameters"].get("seed"),
        "evaluation_parameters": summary["evaluation_parameters"],
        "source_training_run_id": summary.get("source_training_run_id"),
        "source_validation_run_id": summary.get("source_validation_run_id"),
        "source_summary_sha256": record.source_sha256,
        "source_samples_sha256": record.samples_sha256,
        "fingerprints": summary["fingerprints"],
    }
    tracker = ForgeRun(
        tracking,
        stage=str(summary["stage"]),
        algorithm=algorithm,
        job_type="eval",
        dataset=dataset_label,
        run_id=run_id,
        run_config=run_cfg,
        output_dir=summary_path.parent / "forge",
        historical=True,
        notes=(
            f"Historical import of completed sealed E6 --final evaluation "
            f"({benchmark} / {algorithm}). Immutable local JSON/JSONL measurements are unchanged."
        ),
    )
    try:
        if summary.get("by_level"):
            tracker.run.summary.update(
                {
                    f"eval/level_{lvl}_acc": info["accuracy"]
                    for lvl, info in summary["by_level"].items()
                }
            )
        if summary.get("by_subject"):
            tracker.run.summary.update(
                {
                    f"eval/subject_{re.sub(r'[^a-z0-9]+', '_', subj.lower()).strip('_')}_acc": info[
                        "accuracy"
                    ]
                    for subj, info in summary["by_subject"].items()
                }
            )
        tracker.finish(
            summary, samples_path=record.samples_path, analysis=record.statistics
        )
        return str(tracker.run.id), str(tracker.url)
    except BaseException:
        tracker.close(exit_code=1)
        raise
