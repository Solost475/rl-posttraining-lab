import json
import math
import random
import warnings
from dataclasses import asdict, dataclass, field
from itertools import islice
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter
from typing import Any

import torch
import transformers
import yaml
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from algos import sft
from algos.recovery_dataset import load_recovery_dataset
from algos.sft_data import SFTCollator, encode_training_examples, load_training_split
from eval.gsm8k import load_evaluation_config, sha256_file
from monitor import sft_metrics as metrics_module
from monitor import sft_monitor as monitor_module
from monitor.forge import ForgeRun, load_forge_config
from monitor.sft_metrics import perplexity, sample_indices, token_statistics
from monitor.sft_monitor import SFTMonitor, SFTMonitoringConfig, system_metrics
from rewards import verifier as verifier_module
from rollout import hf_backend
from rollout.checkpoints import RECOVERY_ALGORITHMS
from rollout.hf_backend import load_initial, read_initial_manifest

SUPPORTED_SFT_ALGORITHMS = ("SFT", "RSFT", "RSFT-Matched", RECOVERY_ALGORITHMS["rsft"])


@dataclass(frozen=True)
class SFTConfig:
    path: Path
    evaluation_config: Path
    tracking_config: Path | None
    stage: str
    training_seed: int
    learning_rate: float
    epochs: int
    micro_batch_size: int
    gradient_accumulation_steps: int
    max_sequence_length: int
    weight_decay: float
    max_grad_norm: float
    warmup_ratio: float
    gradient_checkpointing: bool
    checkpoint_every_steps: int
    upload_checkpoint_weights: bool
    optimizer_foreach: bool = False
    algorithm: str = "SFT"
    rollout_pool_summary: Path | None = None
    rsft_selection_strategy: str = "random_correct"
    rsft_matched_only: bool = False
    monitoring: SFTMonitoringConfig = field(default_factory=SFTMonitoringConfig)

    def __post_init__(self) -> None:
        for name in (
            "epochs",
            "micro_batch_size",
            "gradient_accumulation_steps",
            "max_sequence_length",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_sequence_length < 2:
            raise ValueError("max_sequence_length must be at least 2")
        if type(self.training_seed) is not int or not 0 <= self.training_seed < 2**32:
            raise ValueError("training_seed must be an integer in [0, 2**32)")
        for name in ("learning_rate", "weight_decay", "max_grad_norm", "warmup_ratio"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if (
            self.learning_rate <= 0
            or self.max_grad_norm <= 0
            or self.weight_decay < 0
            or not 0 <= self.warmup_ratio < 1
        ):
            raise ValueError("Invalid optimizer/scheduler settings")
        if (
            type(self.checkpoint_every_steps) is not int
            or self.checkpoint_every_steps < 0
        ):
            raise ValueError("checkpoint_every_steps must be nonnegative")
        if any(
            type(value) is not bool
            for value in (
                self.gradient_checkpointing,
                self.upload_checkpoint_weights,
                self.optimizer_foreach,
                self.rsft_matched_only,
            )
        ):
            raise ValueError("Training switches must be literal booleans")
        if self.algorithm not in SUPPORTED_SFT_ALGORITHMS:
            raise ValueError(f"algorithm must be one of {SUPPORTED_SFT_ALGORITHMS}")
        if self.algorithm != "SFT" and self.rollout_pool_summary is None:
            raise ValueError(f"{self.algorithm} requires rollout_pool_summary")
        if not isinstance(self.stage, str) or not self.stage:
            raise ValueError("stage must be nonempty")


def load_sft_config(path: Path) -> SFTConfig:
    path = path.expanduser().resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["evaluation_config"] = (path.parent / raw["evaluation_config"]).resolve()
    raw["tracking_config"] = (
        (path.parent / raw["tracking_config"]).resolve()
        if raw.get("tracking_config")
        else None
    )
    if raw.get("rollout_pool_summary"):
        raw["rollout_pool_summary"] = (
            path.parent / raw["rollout_pool_summary"]
        ).resolve()
    raw["monitoring"] = SFTMonitoringConfig(**raw.get("monitoring", {}))
    return SFTConfig(path=path, **raw)


def _write_json(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def save_checkpoint(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    run_dir: Path,
    *,
    step: int,
    provenance: dict[str, Any],
) -> Path:
    """只写独立运行目录，不覆盖 Initial；本阶段保存推理权重，不支持断点续训。"""
    directory = run_dir / "checkpoints" / f"step-{step:06d}"
    directory.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(directory, safe_serialization=True)
    tokenizer.save_pretrained(directory)
    files = {
        str(path.relative_to(directory)): sha256_file(path)
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }
    # 清单最后写：没有清单的目录是未完成 checkpoint，不能当作可用产物。
    path = directory / "checkpoint.json"
    _write_json(
        path,
        {
            "status": "completed",
            "algorithm": provenance.get("algorithm", "SFT"),
            "optimizer_step": step,
            "checkpoint_directory": str(directory.relative_to(run_dir)),
            "resume_supported": False,
            "provenance": provenance,
            "files_sha256": files,
        },
    )
    return path


def run_sft(
    config: SFTConfig,
    output_root: Path,
    *,
    dry_run: bool = False,
    limit: int | None = None,
    max_steps: int | None = None,
) -> dict[str, Any]:
    for name, value in (("limit", limit), ("max_steps", max_steps)):
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError(f"{name} must be a positive integer")
    if not dry_run:
        sft.require_sft_core()
    started = perf_counter()
    evaluation = load_evaluation_config(config.evaluation_config)
    manifest, rows = load_training_split(evaluation.data_manifest)
    initial = read_initial_manifest(evaluation.model_manifest)
    if limit is not None and limit > len(rows):
        raise ValueError("limit exceeds the training split")
    selected = rows if limit is None else rows[:limit]
    recovery = None
    if config.algorithm == RECOVERY_ALGORITHMS["rsft"]:
        assert config.rollout_pool_summary is not None
        recovery = load_recovery_dataset(
            config.rollout_pool_summary,
            evaluation,
            manifest,
            rows,
            algorithm=config.algorithm,
            max_sequence_length=config.max_sequence_length,
            limit=limit,
        )
        tokenizer = recovery.tokenizer
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            Path(initial["local_path"]),
            local_files_only=True,
            trust_remote_code=False,
        )
    provisional = limit is not None or max_steps is not None
    pool_provenance: dict[str, Any] | None = None
    if recovery is not None:
        examples, audit, pool_provenance = (
            recovery.examples,
            recovery.audit,
            recovery.provenance,
        )
    elif config.algorithm == "SFT":
        examples, audit = encode_training_examples(
            selected,
            tokenizer,
            prompt_template=evaluation.prompt_template,
            max_sequence_length=config.max_sequence_length,
        )
    else:
        from algos import rsft

        assert config.rollout_pool_summary is not None
        examples, audit, pool_provenance = rsft.select_and_encode_rsft_examples(
            config.rollout_pool_summary,
            selected,
            tokenizer,
            expected_train_sha256=manifest["splits"]["train"]["sha256"],
            expected_initial_revision=initial["revision"],
            prompt_template=evaluation.prompt_template,
            max_sequence_length=config.max_sequence_length,
            selection_seed=config.training_seed,
            selection_strategy=config.rsft_selection_strategy,
            matched_only=(
                config.rsft_matched_only or config.algorithm == "RSFT-Matched"
            ),
            allow_provisional_pool=provisional,
        )
    selected_count = len(examples) if recovery is not None else len(selected)
    pad_id = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )
    if not isinstance(pad_id, int):
        raise TypeError("Tokenizer must define a padding or EOS token ID")
    tracking = (
        load_forge_config(config.tracking_config) if config.tracking_config else None
    )
    parameters = {
        key: value
        for key, value in asdict(config).items()
        if not isinstance(value, Path)
        and key not in {"tracking_config", "rollout_pool_summary"}
    }
    fingerprints = {
        "training_config": sha256_file(config.path),
        "evaluation_config": sha256_file(config.evaluation_config),
        "data_manifest": sha256_file(evaluation.data_manifest),
        "initial_manifest": sha256_file(evaluation.model_manifest),
        "sft_core": sha256_file(Path(sft.__file__)),
        "metrics_implementation": sha256_file(Path(metrics_module.__file__)),
        "monitoring_implementation": sha256_file(Path(monitor_module.__file__)),
        "sft_training": sha256_file(Path(__file__)),
        "sft_data": sha256_file(Path(__file__).with_name("sft_data.py")),
        "verifier_implementation": sha256_file(Path(verifier_module.__file__)),
        "backend_implementation": sha256_file(Path(hf_backend.__file__)),
    }
    if pool_provenance is not None:
        if recovery is None:
            fingerprints["rsft_implementation"] = sha256_file(Path(rsft.__file__))
        fingerprints["rollout_pool_summary"] = pool_provenance["pool_summary_sha256"]
    algo_slug = config.algorithm.lower().replace("-", "_")
    preparation: dict[str, Any] = {
        "mode": f"{algo_slug}_data_preparation",
        "status": "prepared",
        "dry_run": dry_run,
        "algorithm": config.algorithm,
        "stage": config.stage,
        "provisional": provisional,
        "training_seed": config.training_seed,
        "training_parameters": parameters,
        "initial_model_id": initial["model_id"],
        "initial_revision": initial["revision"],
        "data_source": manifest["source"],
        "train_sha256": manifest["splits"]["train"]["sha256"],
        "validation_sha256": manifest["splits"]["validation"]["sha256"],
        "prompt_template": evaluation.prompt_template,
        "fingerprints": fingerprints,
        "monitoring_profile": "sft-v1",
        "name_suffix": "monitor-v1"
        if config.monitoring.validation_every_steps
        or config.monitoring.generation_every_steps
        else None,
        "entropy_sampling": "deterministic_evenly_spaced_valid_targets_per_microbatch; nats",
        "token_accuracy_scope": "shifted_nonmasked_teacher_forced_targets_not_problem_accuracy",
        "train_split_examples": len(rows),
        "selected_examples": selected_count,
        "included_examples": len(examples),
        "excluded_examples": selected_count - len(examples),
        "included_input_tokens_per_epoch": sum(len(row.input_ids) for row in examples),
        "included_response_tokens_per_epoch": sum(
            len(row.input_ids) - row.prompt_length for row in examples
        ),
        "excluded_input_tokens": sum(
            row["input_tokens"] for row in audit if not row["included"]
        ),
        "max_input_tokens": max(row["input_tokens"] for row in audit),
        "optimizer_steps": 0,
        "generated_tokens": (
            pool_provenance["pool_generated_tokens_total"]
            if pool_provenance is not None
            else 0
        ),
        "preparation_seconds": perf_counter() - started,
    }
    if pool_provenance is not None:
        preparation["rollout_pool_provenance"] = pool_provenance
    output_root.mkdir(parents=True, exist_ok=True)
    run_dir = Path(
        mkdtemp(
            prefix=f"{algo_slug}-prepare-" if dry_run else f"{algo_slug}-train-",
            dir=output_root,
        )
    )
    _write_json(run_dir / "preparation.json", preparation)
    with (run_dir / "examples.jsonl").open("x", encoding="utf-8") as stream:
        for row in audit:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    if dry_run:
        print(
            json.dumps(
                {**preparation, "run_directory": str(run_dir)},
                ensure_ascii=False,
                indent=2,
            )
        )
        return {**preparation, "run_directory": str(run_dir)}

    summary: dict[str, Any] = {
        "mode": f"{algo_slug}_train",
        "status": "running",
        "algorithm": config.algorithm,
        "stage": config.stage,
        "provisional": preparation["provisional"],
        "training_seed": config.training_seed,
        "run_directory": str(run_dir),
        "preparation": "preparation.json",
        "optimizer_steps": 0,
        "forward_microbatches": 0,
        "attempted_microbatches": 0,
        "backward_microbatches": 0,
        "examples_forward": 0,
        "input_tokens_forward": 0,
        "padded_input_tokens_forward": 0,
        "supervised_tokens_forward": 0,
        "completed_compute_seconds": 0.0,
        "checkpoints": [],
        "cost_incomplete": False,
        "gradient_clipped_steps": 0,
        "nonfinite_loss_events": 0,
        "nonfinite_gradient_events": 0,
        "cost_scope": "all_returned_training_forwards_including_uncommitted_accumulation_windows",
        "compute_timing_scope": "synchronized_forward_backward_optimizer_and_inline_metrics_wall_seconds_for_completed_windows",
        "step_work_timing_scope": "data_compute_diagnostics_excludes_current_logging_checkpoint; elapsed_includes_prior_io",
        "sampled_update_scope": "first_trainable_parameter_at_128_deterministic_flat_indices",
        "elapsed_timing_scope": "includes_preparation_tracking_loading_checkpointing_excludes_final_cloud_sync",
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "mixed_precision": "bf16_autocast_fp32_parameters",
        "resume_supported": False,
        "fingerprints": fingerprints,
    }
    if pool_provenance is not None:
        summary["rollout_pool_provenance"] = pool_provenance
    tracker, model, monitor = None, None, None
    failed = False
    phase = "tracking_setup"
    artifacts = {
        "preparation.json": run_dir / "preparation.json",
        "examples.jsonl": run_dir / "examples.jsonl",
        "metrics.jsonl": run_dir / "metrics.jsonl",
    }
    try:
        with (run_dir / "metrics.jsonl").open("x", encoding="utf-8") as metrics_file:
            # 登录和私有项目检查失败时，尚未加载 GPU 权重。
            if tracking is not None and tracking.enabled:
                tracker = ForgeRun(
                    tracking,
                    stage=config.stage,
                    algorithm=config.algorithm,
                    job_type="train",
                    dataset=f"gsm8k-train{len(examples)}",
                    run_id=None,
                    run_config={**preparation, "limit": limit, "max_steps": max_steps},
                    output_dir=run_dir / "forge",
                )
                summary.update(forge_run_id=tracker.run.id, forge_run_url=tracker.url)
            phase = "monitoring_setup"
            monitor = SFTMonitor(
                config.monitoring,
                evaluation,
                tokenizer,
                run_dir,
                max_sequence_length=config.max_sequence_length,
                pad_id=pad_id,
            )
            artifacts.update(
                {
                    "validation.jsonl": monitor.validation_path,
                    "diagnostic_samples.jsonl": monitor.samples_path,
                }
            )
            phase = "model_load"
            random.seed(config.training_seed)
            torch.manual_seed(config.training_seed)
            if recovery is not None:
                _, _, model = hf_backend.load_local_model(recovery.checkpoint)
            else:
                _, _, model = load_initial(evaluation.model_manifest)
            # fp32 主权重保留小更新，算子在 bf16 autocast 内执行；bf16 不需要 GradScaler。
            model.float()
            model.config.use_cache = False
            if config.gradient_checkpointing:
                model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            model.train()
            device = model.device
            if device.type == "cuda":
                summary.update(
                    device_name=torch.cuda.get_device_name(device),
                    cuda_runtime=torch.version.cuda,
                )
            loader = DataLoader(
                examples,
                batch_size=config.micro_batch_size,
                shuffle=True,
                generator=torch.Generator().manual_seed(config.training_seed),
                collate_fn=SFTCollator(pad_id),
                num_workers=0,
            )
            steps_per_epoch = math.ceil(
                len(loader) / config.gradient_accumulation_steps
            )
            planned_steps = steps_per_epoch * config.epochs
            total_steps = (
                planned_steps if max_steps is None else min(planned_steps, max_steps)
            )
            summary.update(
                planned_optimizer_steps=total_steps,
                parameter_dtype=str(model.dtype),
                parameters=sum(p.numel() for p in model.parameters()),
            )
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=config.learning_rate,
                weight_decay=config.weight_decay,
                # foreach 会额外占用接近一份参数的临时缓冲；单卡留出验证/生成余量。
                foreach=config.optimizer_foreach,
            )
            scheduler = transformers.get_linear_schedule_with_warmup(
                optimizer,
                num_warmup_steps=int(total_steps * config.warmup_ratio),
                num_training_steps=total_steps,
            )
            if config.monitoring.evaluate_on_start:
                phase = "monitoring"
                initial_metrics = monitor.run(model, 0)
                if tracker is not None and initial_metrics:
                    tracker.log_metrics(initial_metrics, step=0)
            last_step_finished = perf_counter()
            for epoch in range(config.epochs):
                iterator = iter(loader)
                while True:
                    phase = "data_batch"
                    data_started = perf_counter()
                    window = list(islice(iterator, config.gradient_accumulation_steps))
                    data_seconds = perf_counter() - data_started
                    if not window:
                        break
                    token_counts = [
                        int((batch["labels"][:, 1:] != sft.IGNORE_INDEX).sum())
                        for batch in window
                    ]
                    if any(count == 0 for count in token_counts):
                        raise ValueError("An SFT microbatch has no supervised targets")
                    window_tokens = sum(token_counts)
                    optimizer.zero_grad(set_to_none=True)
                    _synchronize(device)
                    compute_started = perf_counter()
                    window_loss = 0.0
                    window_correct = entropy_sum = entropy_count = 0
                    step_diagnostics = bool(
                        config.monitoring.diagnostics_every_steps
                        and (
                            summary["optimizer_steps"] == 0
                            or (summary["optimizer_steps"] + 1)
                            % config.monitoring.diagnostics_every_steps
                            == 0
                        )
                    )
                    for batch, tokens in zip(window, token_counts, strict=True):
                        summary["attempted_microbatches"] += 1
                        phase = "forward"
                        batch = {
                            name: value.to(device) for name, value in batch.items()
                        }
                        with torch.autocast(
                            device_type=device.type,
                            dtype=torch.bfloat16,
                            enabled=device.type == "cuda",
                        ):
                            logits = model(
                                input_ids=batch["input_ids"],
                                attention_mask=batch["attention_mask"],
                                use_cache=False,
                            ).logits
                            summary["forward_microbatches"] += 1
                            summary["examples_forward"] += batch["input_ids"].shape[0]
                            summary["input_tokens_forward"] += int(
                                batch["attention_mask"].sum()
                            )
                            summary["padded_input_tokens_forward"] += batch[
                                "input_ids"
                            ].numel()
                            summary["supervised_tokens_forward"] += tokens
                            phase = "loss"
                            loss = sft.compute_sft_loss(logits, batch["labels"])
                        if (
                            loss.ndim != 0
                            or not loss.requires_grad
                            or not torch.isfinite(loss).item()
                        ):
                            if not torch.isfinite(loss).all().item():
                                summary["nonfinite_loss_events"] += 1
                            raise FloatingPointError(
                                "SFT loss must be a finite differentiable scalar"
                            )
                        stats = token_statistics(
                            logits,
                            batch["labels"],
                            entropy_tokens=config.monitoring.entropy_tokens_per_batch
                            if step_diagnostics
                            else 0,
                        )
                        window_correct += stats["correct"]
                        entropy_sum += stats["entropy_sum"]
                        entropy_count += stats["entropy_tokens"]
                        # 按整个累积窗口的回答 token 归约，避免短回答或末尾小 batch 权重偏大。
                        weight = tokens / window_tokens
                        window_loss += loss.detach().item() * weight
                        phase = "backward"
                        (loss * weight).backward()
                        summary["backward_microbatches"] += 1
                        del logits, loss
                    phase = "optimizer_step"
                    if not any(p.grad is not None for p in model.parameters()):
                        raise RuntimeError("SFT loss produced no model gradients")
                    try:
                        grad_norm = torch.nn.utils.clip_grad_norm_(
                            model.parameters(),
                            config.max_grad_norm,
                            error_if_nonfinite=True,
                        )
                    except RuntimeError as error:
                        if "non-finite" in str(error):
                            summary["nonfinite_gradient_events"] += 1
                        raise
                    summary["gradient_clipped_steps"] += int(
                        float(grad_norm) > config.max_grad_norm
                    )
                    sampled = None
                    if step_diagnostics:
                        parameter = next(
                            p for p in model.parameters() if p.requires_grad
                        )
                        indices = sample_indices(parameter.numel(), 128, device)
                        sampled = (
                            parameter.detach().reshape(-1)[indices].float().clone()
                        )
                    learning_rate = optimizer.param_groups[0]["lr"]
                    optimizer.step()
                    scheduler.step()
                    _synchronize(device)
                    summary["optimizer_steps"] += 1
                    seconds = perf_counter() - compute_started
                    summary["completed_compute_seconds"] += seconds
                    step = summary["optimizer_steps"]
                    metrics = {
                        "train/loss": window_loss,
                        "train/mean_token_accuracy": window_correct / window_tokens,
                        "train/gradient_clipped": int(
                            float(grad_norm) > config.max_grad_norm
                        ),
                        "train/gradient_clip_fraction": summary[
                            "gradient_clipped_steps"
                        ]
                        / step,
                        "health/nonfinite_loss_events": summary[
                            "nonfinite_loss_events"
                        ],
                        "time/data_seconds": data_seconds,
                        "time/compute_seconds": seconds,
                        "train/padding_fraction": 1
                        - sum(int(batch["attention_mask"].sum()) for batch in window)
                        / sum(batch["input_ids"].numel() for batch in window),
                        "train/learning_rate": learning_rate,
                        "train/input_tokens_per_second": sum(
                            int(batch["attention_mask"].sum()) for batch in window
                        )
                        / seconds,
                        "train/supervised_tokens_per_second": window_tokens / seconds,
                        "train/gradient_norm": float(grad_norm),
                        "train/epoch": epoch
                        + min((step - epoch * steps_per_epoch) / steps_per_epoch, 1.0),
                        "cost/input_tokens": summary["input_tokens_forward"],
                        "cost/supervised_tokens": summary["supervised_tokens_forward"],
                        "cost/compute_seconds": summary["completed_compute_seconds"],
                    }
                    if device.type == "cuda":
                        metrics["memory/peak_allocated_bytes"] = (
                            torch.cuda.max_memory_allocated(device)
                        )
                        metrics["memory/peak_reserved_bytes"] = (
                            torch.cuda.max_memory_reserved(device)
                        )
                    ppl = perplexity(window_loss)
                    if ppl is not None:
                        metrics["train/perplexity"] = ppl
                    exposures = sum(batch["input_ids"].shape[0] for batch in window)
                    metrics["train/examples_per_step"] = exposures
                    metrics["train/supervised_tokens_per_step"] = window_tokens
                    metrics["train/mean_response_tokens"] = window_tokens / exposures
                    metrics["train/max_sequence_tokens"] = max(
                        int(batch["attention_mask"].sum(-1).max()) for batch in window
                    )
                    if entropy_count:
                        metrics["train/entropy_sampled"] = entropy_sum / entropy_count
                        metrics["train/entropy_sample_tokens"] = entropy_count
                    if sampled is not None:
                        updated = parameter.detach().reshape(-1)[indices].float()
                        denominator = float(sampled.norm())
                        if denominator:
                            metrics["train/update_to_weight_ratio_sampled"] = (
                                float((updated - sampled).norm()) / denominator
                            )
                    if step_diagnostics:
                        metrics.update(system_metrics(run_dir, device))
                    phase = "monitoring"
                    metrics.update(monitor.run(model, step, final=step == total_steps))
                    metrics["time/step_work_seconds"] = (
                        perf_counter() - last_step_finished
                    )
                    metrics["time/elapsed_seconds"] = perf_counter() - started
                    metrics["train/input_tokens_per_second_end_to_end"] = summary[
                        "input_tokens_forward"
                    ] / (perf_counter() - started)
                    metrics["health/nonfinite_gradient_events"] = summary[
                        "nonfinite_gradient_events"
                    ]
                    metrics["cost/validation_seconds"] = monitor.totals[
                        "validation_seconds_total"
                    ]
                    metrics["cost/diagnostic_generation_seconds"] = monitor.totals[
                        "diagnostic_generation_seconds_total"
                    ]
                    metrics["cost/diagnostic_generated_tokens"] = monitor.totals[
                        "diagnostic_generated_tokens"
                    ]
                    summary["last_completed_step_metrics"] = metrics
                    record = {"train/optimizer_step": step, **metrics}
                    metrics_file.write(json.dumps(record) + "\n")
                    metrics_file.flush()
                    phase = "tracking_log"
                    if tracker is not None:
                        tracker.log_metrics(metrics, step=step)
                    phase = "checkpoint_save"
                    if (
                        config.checkpoint_every_steps
                        and step % config.checkpoint_every_steps == 0
                    ):
                        checkpoint = save_checkpoint(
                            model,
                            tokenizer,
                            run_dir,
                            step=step,
                            provenance={
                                **preparation,
                                "forge_training_run_id": summary.get("forge_run_id"),
                                "forge_training_run_url": summary.get("forge_run_url"),
                            },
                        )
                        summary["checkpoints"].append(
                            str(checkpoint.relative_to(run_dir))
                        )
                    last_step_finished = perf_counter()
                    if step >= total_steps:
                        break
                if summary["optimizer_steps"] >= total_steps:
                    break
            phase = "checkpoint_save"
            step = summary["optimizer_steps"]
            final_relative = f"checkpoints/step-{step:06d}/checkpoint.json"
            if final_relative not in summary["checkpoints"]:
                checkpoint = save_checkpoint(
                    model,
                    tokenizer,
                    run_dir,
                    step=step,
                    provenance={
                        **preparation,
                        "forge_training_run_id": summary.get("forge_run_id"),
                        "forge_training_run_url": summary.get("forge_run_url"),
                    },
                )
                summary["checkpoints"].append(str(checkpoint.relative_to(run_dir)))
            summary["final_checkpoint"] = str(Path(final_relative).parent)
            summary["status"] = "completed"
    except BaseException as error:
        failed = True
        summary.update(
            status="failed", failed_stage=phase, error_type=type(error).__name__
        )
        summary["cost_incomplete"] = phase in {
            "model_load",
            "forward",
            "loss",
            "backward",
            "optimizer_step",
        }
        raise
    finally:
        if monitor is not None:
            summary.update(monitor.totals)
            summary["last_validation_metrics"] = monitor.last_metrics
            summary["cost_incomplete"] = (
                summary["cost_incomplete"]
                or monitor.totals["monitoring_cost_incomplete"]
            )
        summary["elapsed_seconds"] = perf_counter() - started
        if model is not None and model.device.type == "cuda":
            summary.update(
                peak_memory_allocated_bytes=torch.cuda.max_memory_allocated(
                    model.device
                ),
                peak_memory_reserved_bytes=torch.cuda.max_memory_reserved(model.device),
            )
        _write_json(run_dir / "training.json", summary)
        if tracker is not None:
            for relative in summary["checkpoints"]:
                artifacts[relative] = run_dir / relative
                if config.upload_checkpoint_weights:
                    for path in (run_dir / relative).parent.rglob("*"):
                        if path.is_file():
                            artifacts[str(path.relative_to(run_dir))] = path
            try:
                tracker.finish_training(summary, artifacts)
                _write_json(
                    run_dir / "tracking.json", {"status": "synced", "url": tracker.url}
                )
            except Exception as error:
                try:
                    tracker.close(exit_code=1)
                except Exception:  # noqa: BLE001 - 清理失败不能遮住原始异常。
                    warnings.warn(
                        "Forge close failed; local records are preserved", stacklevel=2
                    )
                _write_json(
                    run_dir / "tracking.json",
                    {"status": "failed", "error_type": type(error).__name__},
                )
                if not failed:
                    raise
                warnings.warn(
                    "Forge final sync failed; local training records are preserved",
                    stacklevel=2,
                )
        print("SFT report:", run_dir / "training.json")
    return summary
