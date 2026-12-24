"""单卡 DPO 训练闭环：参考模型对数概率预计算、FP32 主权重训练、周期监控与 Forge 上报。"""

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
from transformers import AutoTokenizer, PreTrainedModel

from algos import dpo, dpo_data, sft
from algos.dpo_data import DPOCollator, DPOPair, select_and_encode_dpo_pairs
from algos.recovery_dataset import load_recovery_dataset
from algos.sft_data import load_training_split
from algos.sft_training import save_checkpoint
from eval.gsm8k import load_evaluation_config, sha256_file
from monitor import sft_monitor as monitor_module
from monitor.forge import ForgeRun, load_forge_config
from monitor.sft_metrics import sample_indices
from monitor.sft_monitor import SFTMonitor, SFTMonitoringConfig, system_metrics
from rewards import verifier as verifier_module
from rollout import hf_backend
from rollout.checkpoints import RECOVERY_ALGORITHMS
from rollout.hf_backend import load_initial, read_initial_manifest


@dataclass(frozen=True)
class DPOConfig:
    path: Path
    evaluation_config: Path
    tracking_config: Path | None
    rollout_pool_summary: Path
    stage: str
    training_seed: int
    beta: float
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
    ref_precompute_batch_size: int = 8
    optimizer_foreach: bool = False
    monitoring: SFTMonitoringConfig = field(default_factory=SFTMonitoringConfig)
    algorithm: str = "DPO"

    def __post_init__(self) -> None:
        if self.algorithm not in (
            "DPO",
            RECOVERY_ALGORITHMS["sampled"],
            RECOVERY_ALGORITHMS["greedy"],
        ):
            raise ValueError("Unknown DPO algorithm")
        for name in (
            "epochs",
            "micro_batch_size",
            "gradient_accumulation_steps",
            "max_sequence_length",
            "ref_precompute_batch_size",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_sequence_length < 2:
            raise ValueError("max_sequence_length must be at least 2")
        if type(self.training_seed) is not int or not 0 <= self.training_seed < 2**32:
            raise ValueError("training_seed must be an integer in [0, 2**32)")
        for name in (
            "beta",
            "learning_rate",
            "weight_decay",
            "max_grad_norm",
            "warmup_ratio",
        ):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if (
            self.beta <= 0
            or self.learning_rate <= 0
            or self.max_grad_norm <= 0
            or self.weight_decay < 0
            or not 0 <= self.warmup_ratio < 1
        ):
            raise ValueError("Invalid DPO optimizer/scheduler settings")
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
            )
        ):
            raise ValueError("Training switches must be literal booleans")
        if not isinstance(self.stage, str) or not self.stage:
            raise ValueError("stage must be nonempty")


def load_dpo_config(path: Path) -> DPOConfig:
    path = path.expanduser().resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["evaluation_config"] = (path.parent / raw["evaluation_config"]).resolve()
    raw["rollout_pool_summary"] = (path.parent / raw["rollout_pool_summary"]).resolve()
    raw["tracking_config"] = (
        (path.parent / raw["tracking_config"]).resolve()
        if raw.get("tracking_config")
        else None
    )
    raw["monitoring"] = SFTMonitoringConfig(**raw.get("monitoring", {}))
    return DPOConfig(path=path, **raw)


def _write_json(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def precompute_reference_logprobs(
    model: PreTrainedModel,
    pairs: list[DPOPair],
    *,
    pad_id: int,
    batch_size: int,
) -> dict[str, float | int]:
    """在更新权重前用冻结 Initial 预计算全部偏好对的参考对数概率。

    单卡 16GB 显存关键工程优化：
    1. 无需在显存里同时常驻 policy + reference 两份权重（省下约 1~2 GiB 显存）。
    2. 预计算与后续训练使用完全一致的权重精度（FP32 主权重 + CUDA bf16 autocast），
       保证第 0 步 policy == ref 时隐式奖励差精确为 0、初始 DPO 损失精确为 ln(2)。
    """
    was_training = model.training
    model.eval()
    device = model.device
    collator = DPOCollator(pad_id)
    total_input_tokens = 0
    _synchronize(device)
    started = perf_counter()

    with torch.inference_mode():
        for start in range(0, len(pairs), batch_size):
            chunk = pairs[start : start + batch_size]
            batch = collator(chunk)
            for prefix, field_name in (
                ("chosen", "ref_chosen_logp"),
                ("rejected", "ref_rejected_logp"),
            ):
                input_ids = batch[f"{prefix}_input_ids"].to(device)
                attention_mask = batch[f"{prefix}_attention_mask"].to(device)
                prompt_lengths = batch[f"{prefix}_prompt_lengths"].to(device)
                labels = sft.build_response_labels(
                    input_ids, attention_mask, prompt_lengths
                )
                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.bfloat16,
                    enabled=device.type == "cuda",
                ):
                    logits = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        use_cache=False,
                    ).logits
                seq_logps, _ = dpo.compute_sequence_logprobs(logits, labels)
                if not torch.isfinite(seq_logps).all().item():
                    raise FloatingPointError(
                        "Non-finite reference logprob during DPO precomputation"
                    )
                total_input_tokens += int(attention_mask.sum().item())
                for item, value in zip(chunk, seq_logps.cpu().tolist(), strict=True):
                    setattr(item, field_name, float(value))
                del logits, seq_logps, labels

    _synchronize(device)
    elapsed = perf_counter() - started
    model.train(was_training)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "ref_precompute_pairs": len(pairs),
        "ref_precompute_input_tokens": total_input_tokens,
        "ref_precompute_seconds": elapsed,
    }


def run_dpo(
    config: DPOConfig,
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
        dpo.require_dpo_core()
    started = perf_counter()
    evaluation = load_evaluation_config(config.evaluation_config)
    manifest, rows = load_training_split(evaluation.data_manifest)
    initial = read_initial_manifest(evaluation.model_manifest)
    if limit is not None and limit > len(rows):
        raise ValueError("limit exceeds the training split")
    selected = rows if limit is None else rows[:limit]
    provisional = limit is not None or max_steps is not None
    recovery = None
    if config.algorithm == "DPO":
        tokenizer = AutoTokenizer.from_pretrained(
            Path(initial["local_path"]),
            local_files_only=True,
            trust_remote_code=False,
        )
        pairs, audit, pool_provenance = select_and_encode_dpo_pairs(
            config.rollout_pool_summary,
            selected,
            tokenizer,
            expected_train_sha256=manifest["splits"]["train"]["sha256"],
            expected_initial_revision=initial["revision"],
            prompt_template=evaluation.prompt_template,
            max_sequence_length=config.max_sequence_length,
            selection_seed=config.training_seed,
            allow_provisional_pool=provisional,
        )
    else:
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
        pairs, audit, pool_provenance = (
            recovery.pairs,
            recovery.audit,
            recovery.provenance,
        )
    selected_count = len(pairs) if recovery is not None else len(selected)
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
        "rollout_pool_summary": pool_provenance["pool_summary_sha256"],
        "dpo_core": sha256_file(Path(dpo.__file__)),
        "dpo_data": sha256_file(Path(dpo_data.__file__)),
        "dpo_training": sha256_file(Path(__file__)),
        "sft_core": sha256_file(Path(sft.__file__)),
        "monitoring_implementation": sha256_file(Path(monitor_module.__file__)),
        "verifier_implementation": sha256_file(Path(verifier_module.__file__)),
        "backend_implementation": sha256_file(Path(hf_backend.__file__)),
    }
    preparation: dict[str, Any] = {
        "mode": "dpo_data_preparation",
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
        "monitoring_profile": "dpo-v1",
        "name_suffix": "monitor-v1"
        if config.monitoring.validation_every_steps
        or config.monitoring.generation_every_steps
        else None,
        "train_split_examples": len(rows),
        "selected_examples": selected_count,
        "included_pairs": len(pairs),
        "excluded_examples": selected_count - len(pairs),
        "included_input_tokens_per_epoch": sum(
            len(p.chosen_input_ids) + len(p.rejected_input_ids) for p in pairs
        ),
        "included_response_tokens_per_epoch": sum(
            (len(p.chosen_input_ids) - p.chosen_prompt_length)
            + (len(p.rejected_input_ids) - p.rejected_prompt_length)
            for p in pairs
        ),
        "max_input_tokens": max(
            max(len(p.chosen_input_ids), len(p.rejected_input_ids)) for p in pairs
        ),
        "optimizer_steps": 0,
        "generated_tokens": pool_provenance["pool_generated_tokens_total"],
        "rollout_pool_provenance": pool_provenance,
        "preparation_seconds": perf_counter() - started,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    run_dir = Path(
        mkdtemp(prefix="dpo-prepare-" if dry_run else "dpo-train-", dir=output_root)
    )
    _write_json(run_dir / "preparation.json", preparation)
    with (run_dir / "pairs.jsonl").open("x", encoding="utf-8") as stream:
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
        "mode": "dpo_train",
        "status": "running",
        "algorithm": config.algorithm,
        "stage": config.stage,
        "provisional": provisional,
        "training_seed": config.training_seed,
        "beta": config.beta,
        "run_directory": str(run_dir),
        "preparation": "preparation.json",
        "optimizer_steps": 0,
        "forward_microbatches": 0,
        "attempted_microbatches": 0,
        "backward_microbatches": 0,
        "pairs_forward": 0,
        "input_tokens_forward": 0,
        "supervised_tokens_forward": 0,
        "completed_compute_seconds": 0.0,
        "checkpoints": [],
        "cost_incomplete": False,
        "gradient_clipped_steps": 0,
        "nonfinite_loss_events": 0,
        "nonfinite_gradient_events": 0,
        "cost_scope": "all_returned_training_and_ref_precompute_forwards_plus_rollout_pool_cost",
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "mixed_precision": "bf16_autocast_fp32_parameters",
        "reference_strategy": "precomputed_fp32_weights_bf16_autocast_logps",
        "resume_supported": False,
        "fingerprints": fingerprints,
        "rollout_pool_provenance": pool_provenance,
    }
    tracker, model, monitor = None, None, None
    failed = False
    phase = "tracking_setup"
    artifacts = {
        "preparation.json": run_dir / "preparation.json",
        "pairs.jsonl": run_dir / "pairs.jsonl",
        "metrics.jsonl": run_dir / "metrics.jsonl",
    }

    try:
        with (run_dir / "metrics.jsonl").open("x", encoding="utf-8") as metrics_file:
            if tracking is not None and tracking.enabled:
                tracker = ForgeRun(
                    tracking,
                    stage=config.stage,
                    algorithm=config.algorithm,
                    job_type="train",
                    dataset=f"gsm8k-pairs{len(pairs)}",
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
            # 在第一次更新前，直接用与策略相同的起始权重预计算固定参考概率。
            if recovery is not None:
                _, _, model = hf_backend.load_local_model(recovery.checkpoint)
            else:
                _, _, model = load_initial(evaluation.model_manifest)
            model.float()
            model.config.use_cache = False

            phase = "ref_precompute"
            ref_stats = precompute_reference_logprobs(
                model,
                pairs,
                pad_id=pad_id,
                batch_size=config.ref_precompute_batch_size,
            )
            summary.update(ref_stats)
            summary["input_tokens_forward"] += int(
                ref_stats["ref_precompute_input_tokens"]
            )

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

            batches_per_epoch = math.ceil(len(pairs) / config.micro_batch_size)
            steps_per_epoch = math.ceil(
                batches_per_epoch / config.gradient_accumulation_steps
            )
            total_steps = steps_per_epoch * config.epochs
            if max_steps is not None:
                total_steps = min(total_steps, max_steps)
            summary["planned_optimizer_steps"] = total_steps

            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=config.learning_rate,
                weight_decay=config.weight_decay,
                foreach=config.optimizer_foreach,
            )
            warmup = int(total_steps * config.warmup_ratio)

            def lr_scale(step_index: int) -> float:
                if warmup > 0 and step_index < warmup:
                    return (step_index + 1) / warmup
                remaining = max(1, total_steps - warmup)
                return max(0.0, (total_steps - step_index) / remaining)

            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
            params = [p for p in model.parameters() if p.requires_grad]
            summary["parameter_dtype"] = str(params[0].dtype)
            summary["parameters"] = sum(p.numel() for p in params)
            probe_param = params[0]
            probe_indices = sample_indices(probe_param.numel(), 128, probe_param.device)

            if config.monitoring.evaluate_on_start:
                phase = "monitoring_start"
                start_metrics = monitor.run(model, step=0)
                if tracker is not None and start_metrics:
                    tracker.log_metrics(
                        {**start_metrics, **system_metrics(run_dir, device)}, step=0
                    )

            collator = DPOCollator(pad_id)
            autocast_enabled = device.type == "cuda"
            last_step_finished = perf_counter()

            for epoch in range(config.epochs):
                generator = torch.Generator().manual_seed(config.training_seed + epoch)
                loader = DataLoader(
                    pairs,
                    batch_size=config.micro_batch_size,
                    shuffle=True,
                    collate_fn=collator,
                    generator=generator,
                )
                iterator = iter(loader)
                while True:
                    phase = "data_load"
                    data_started = perf_counter()
                    window = list(islice(iterator, config.gradient_accumulation_steps))
                    data_seconds = perf_counter() - data_started
                    if not window:
                        break

                    optimizer.zero_grad(set_to_none=True)
                    window_pairs = sum(
                        batch["chosen_input_ids"].shape[0] for batch in window
                    )
                    window_inputs = 0
                    window_supervised = 0
                    loss_sum = 0.0
                    chosen_reward_sum = 0.0
                    rejected_reward_sum = 0.0
                    margin_sum = 0.0
                    acc_sum = 0.0
                    chosen_logp_sum = 0.0
                    rejected_logp_sum = 0.0
                    chosen_logratio_sum = 0.0
                    rejected_logratio_sum = 0.0

                    _synchronize(device)
                    step_started = perf_counter()
                    for batch in window:
                        pair_count = int(batch["chosen_input_ids"].shape[0])
                        chosen_ids = batch["chosen_input_ids"].to(device)
                        chosen_mask = batch["chosen_attention_mask"].to(device)
                        chosen_prompts = batch["chosen_prompt_lengths"].to(device)
                        rejected_ids = batch["rejected_input_ids"].to(device)
                        rejected_mask = batch["rejected_attention_mask"].to(device)
                        rejected_prompts = batch["rejected_prompt_lengths"].to(device)
                        ref_chosen = batch["ref_chosen_logps"].to(device)
                        ref_rejected = batch["ref_rejected_logps"].to(device)

                        chosen_labels = sft.build_response_labels(
                            chosen_ids, chosen_mask, chosen_prompts
                        )
                        rejected_labels = sft.build_response_labels(
                            rejected_ids, rejected_mask, rejected_prompts
                        )

                        phase = "forward"
                        summary["attempted_microbatches"] += 1
                        with torch.autocast(
                            device_type="cuda",
                            dtype=torch.bfloat16,
                            enabled=autocast_enabled,
                        ):
                            chosen_logits = model(
                                input_ids=chosen_ids,
                                attention_mask=chosen_mask,
                                use_cache=False,
                            ).logits
                            policy_chosen_logps, chosen_toks = (
                                dpo.compute_sequence_logprobs(
                                    chosen_logits, chosen_labels
                                )
                            )
                            del chosen_logits

                            rejected_logits = model(
                                input_ids=rejected_ids,
                                attention_mask=rejected_mask,
                                use_cache=False,
                            ).logits
                            policy_rejected_logps, rejected_toks = (
                                dpo.compute_sequence_logprobs(
                                    rejected_logits, rejected_labels
                                )
                            )
                            del rejected_logits

                        batch_inputs = int(
                            chosen_mask.sum().item() + rejected_mask.sum().item()
                        )
                        batch_supervised = int(
                            chosen_toks.sum().item() + rejected_toks.sum().item()
                        )
                        summary["forward_microbatches"] += 1
                        summary["pairs_forward"] += pair_count
                        summary["input_tokens_forward"] += batch_inputs
                        summary["supervised_tokens_forward"] += batch_supervised
                        window_inputs += batch_inputs
                        window_supervised += batch_supervised

                        phase = "loss"
                        loss, dpo_stats = dpo.compute_dpo_loss(
                            policy_chosen_logps,
                            policy_rejected_logps,
                            ref_chosen,
                            ref_rejected,
                            beta=config.beta,
                        )
                        if not torch.isfinite(loss).item():
                            summary["nonfinite_loss_events"] += 1
                            raise FloatingPointError("Non-finite DPO loss encountered")

                        phase = "backward"
                        # 按有效累积窗口内的偏好对总数加权平均，保证完整窗口与尾部窗口梯度尺度一致。
                        (loss * (pair_count / window_pairs)).backward()
                        summary["backward_microbatches"] += 1

                        loss_sum += loss.detach().item() * pair_count
                        chosen_reward_sum += float(
                            dpo_stats["chosen_rewards"].sum().item()
                        )
                        rejected_reward_sum += float(
                            dpo_stats["rejected_rewards"].sum().item()
                        )
                        margin_sum += float(dpo_stats["reward_margins"].sum().item())
                        acc_sum += float(dpo_stats["reward_accuracies"].sum().item())
                        chosen_logp_sum += float(
                            policy_chosen_logps.detach().sum().item()
                        )
                        rejected_logp_sum += float(
                            policy_rejected_logps.detach().sum().item()
                        )
                        chosen_logratio_sum += float(
                            dpo_stats["chosen_logratios"].sum().item()
                        )
                        rejected_logratio_sum += float(
                            dpo_stats["rejected_logratios"].sum().item()
                        )

                    phase = "optimizer_step"
                    next_step = summary["optimizer_steps"] + 1
                    run_diagnostics = (
                        config.monitoring.diagnostics_every_steps > 0
                        and (
                            next_step % config.monitoring.diagnostics_every_steps == 0
                            or next_step == total_steps
                        )
                    )
                    before_probe = (
                        probe_param.detach().reshape(-1)[probe_indices].float().clone()
                        if run_diagnostics
                        else None
                    )
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        params, config.max_grad_norm
                    )
                    if not torch.isfinite(grad_norm).item():
                        summary["nonfinite_gradient_events"] += 1
                        raise FloatingPointError("Non-finite DPO gradient norm")
                    for param in params:
                        if (
                            param.grad is not None
                            and not torch.isfinite(param.grad).all().item()
                        ):
                            summary["nonfinite_gradient_events"] += 1
                            raise FloatingPointError("Non-finite DPO gradient")

                    clipped = int(grad_norm.item() > config.max_grad_norm)
                    learning_rate = optimizer.param_groups[0]["lr"]
                    optimizer.step()
                    scheduler.step()
                    _synchronize(device)
                    step_seconds = perf_counter() - step_started

                    summary["optimizer_steps"] += 1
                    summary["gradient_clipped_steps"] += clipped
                    summary["completed_compute_seconds"] += step_seconds
                    step = summary["optimizer_steps"]

                    metrics: dict[str, int | float] = {
                        "train/loss": loss_sum / window_pairs,
                        "train/rewards_chosen": chosen_reward_sum / window_pairs,
                        "train/rewards_rejected": rejected_reward_sum / window_pairs,
                        "train/rewards_margin": margin_sum / window_pairs,
                        "train/rewards_accuracy": acc_sum / window_pairs,
                        "train/logps_chosen": chosen_logp_sum / window_pairs,
                        "train/logps_rejected": rejected_logp_sum / window_pairs,
                        "train/logratios_chosen": chosen_logratio_sum / window_pairs,
                        "train/logratios_rejected": (
                            rejected_logratio_sum / window_pairs
                        ),
                        "train/learning_rate": learning_rate,
                        "train/gradient_norm": float(grad_norm.item()),
                        "train/gradient_clipped": clipped,
                        "train/gradient_clip_fraction": (
                            summary["gradient_clipped_steps"] / step
                        ),
                        "train/pairs_per_step": window_pairs,
                        "train/epoch": min(
                            float(config.epochs),
                            summary["pairs_forward"] / len(pairs),
                        ),
                        "cost/input_tokens": summary["input_tokens_forward"],
                        "cost/supervised_tokens": summary["supervised_tokens_forward"],
                        "cost/compute_seconds": summary["completed_compute_seconds"],
                        "time/data_seconds": data_seconds,
                        "time/compute_seconds": step_seconds,
                        "health/nonfinite_loss_events": summary[
                            "nonfinite_loss_events"
                        ],
                        "health/nonfinite_gradient_events": summary[
                            "nonfinite_gradient_events"
                        ],
                    }
                    if device.type == "cuda":
                        metrics["memory/peak_allocated_bytes"] = (
                            torch.cuda.max_memory_allocated(device)
                        )
                        metrics["memory/peak_reserved_bytes"] = (
                            torch.cuda.max_memory_reserved(device)
                        )

                    if run_diagnostics and before_probe is not None:
                        after_probe = (
                            probe_param.detach().reshape(-1)[probe_indices].float()
                        )
                        denom = float(before_probe.norm().item())
                        metrics["diagnostics/sampled_relative_update"] = (
                            float((after_probe - before_probe).norm().item()) / denom
                            if denom > 0
                            else 0.0
                        )
                        metrics.update(system_metrics(run_dir, device))

                    is_final = step >= total_steps
                    phase = "monitoring"
                    metrics.update(monitor.run(model, step=step, final=is_final))
                    metrics["time/step_work_seconds"] = (
                        perf_counter() - last_step_finished
                    )
                    metrics["time/elapsed_seconds"] = perf_counter() - started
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
            status="failed",
            failed_stage=phase,
            error_type=type(error).__name__,
            error=str(error),
        )
        summary["cost_incomplete"] = phase in {
            "model_load",
            "ref_precompute",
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
                except Exception:  # noqa: BLE001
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
        print("DPO report:", run_dir / "training.json")
    return summary
