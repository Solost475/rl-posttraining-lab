"""单卡在线 PPO（共享主干 Actor + Value Head + 逐 token GAE）训练闭环。

设计要点（严格与 925 轮 GRPO / Dr.GRPO / RLOO 单变量对齐，适配单张 16GB RTX 5070 Ti）：
1. 共享主干 + 轻量 ValueHead（仅 +897 参数）替代独立第二份 0.5B Critic 模型，
   保持峰值显存与 GRPO 同级（~10.5 GiB），并通过 AdamW 双参数组为 Value Head 分配更高学习率
   （critic_learning_rate=5e-5 vs actor learning_rate=1e-6）缓解 Critic 冷启动拟合滞后。
2. 复用完全相同的在线批量左填充 Rollout（临时关 gradient checkpointing、开 KV Cache + bf16）、
   FP32 同口径 CPU 卸载参考模型与 micro_batch_size=1 逐序列 token-weighted 精确梯度累积。
3. 与 GRPO 的唯一核心机制差异：用 Critic Value Head + 逐 token GAE（γ=1.0, λ=0.95）
   替代无 Critic 组均值基线——全对/全错组也能产生非零 TD 误差与价值/策略梯度，同时如实记录
   Critic 解释方差（explained_variance）、价值损失、显存峰值与步时开销以检验假设 H8。
"""

from __future__ import annotations

import json
import math
import random
import warnings
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter
from typing import Any

import torch
import transformers
import yaml
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from algos import grpo, ppo, sft
from algos.grpo_training import (
    _autocast_context,
    _build_sequence_tensors,
    _compute_batch_logprobs_no_grad,
    _create_frozen_ref_model,
    _encode_prompt_ids,
    _lr_multiplier,
    _make_prompt_schedule,
    _synchronize,
    _write_json,
)
from algos.sft_data import load_training_split
from algos.sft_training import save_checkpoint
from eval.gsm8k import load_evaluation_config, render_prompt, sha256_file
from monitor import sft_monitor as monitor_module
from monitor.forge import ForgeRun, load_forge_config
from monitor.sft_monitor import SFTMonitor, SFTMonitoringConfig, system_metrics
from rewards import verifier as verifier_module
from rewards.verifier import load_verifier_config, verify_response
from rollout import hf_backend
from rollout.hf_backend import generate_grouped, load_initial, read_initial_manifest


@dataclass(frozen=True)
class PPOConfig:
    path: Path
    evaluation_config: Path
    tracking_config: Path | None
    stage: str
    algorithm: str
    training_seed: int
    # 在线 Rollout 参数（与 GRPO 1:1 严格对齐）
    prompts_per_step: int
    group_size: int
    rollout_steps: int
    max_new_tokens: int
    temperature: float
    top_p: float
    top_k: int
    # PPO + GAE 核心算法参数
    gamma: float
    gae_lambda: float
    clip_eps: float
    value_clip_eps: float
    vf_coef: float
    kl_beta: float
    kl_in_reward: bool
    normalize_advantages: bool
    num_iterations: int
    # 优化器与单卡显存参数
    learning_rate: float
    critic_learning_rate: float
    max_sequence_length: int
    weight_decay: float
    max_grad_norm: float
    warmup_ratio: float
    gradient_checkpointing: bool
    checkpoint_every_steps: int
    upload_checkpoint_weights: bool
    optimizer_foreach: bool = False
    ref_model_offload_to_cpu: bool = True
    monitoring: SFTMonitoringConfig = field(default_factory=SFTMonitoringConfig)

    def __post_init__(self) -> None:
        if self.algorithm != "PPO":
            raise ValueError("PPOConfig requires algorithm == 'PPO'")
        if not isinstance(self.stage, str) or not self.stage:
            raise ValueError("stage must be nonempty")
        if type(self.training_seed) is not int or not 0 <= self.training_seed < 2**32:
            raise ValueError("training_seed must be an integer in [0, 2**32)")
        for name in (
            "prompts_per_step",
            "group_size",
            "rollout_steps",
            "max_new_tokens",
            "num_iterations",
            "max_sequence_length",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.top_k) is not int or self.top_k < 0:
            raise ValueError("top_k must be a nonnegative integer")
        if (
            type(self.checkpoint_every_steps) is not int
            or self.checkpoint_every_steps < 0
        ):
            raise ValueError("checkpoint_every_steps must be nonnegative")
        for name in (
            "temperature",
            "top_p",
            "gamma",
            "gae_lambda",
            "clip_eps",
            "value_clip_eps",
            "vf_coef",
            "kl_beta",
            "learning_rate",
            "critic_learning_rate",
            "weight_decay",
            "max_grad_norm",
            "warmup_ratio",
        ):
            val = getattr(self, name)
            if type(val) not in (int, float) or not math.isfinite(val):
                raise ValueError(f"{name} must be finite")
        if (
            self.temperature <= 0
            or not 0 < self.top_p <= 1
            or not 0.0 <= self.gamma <= 1.0
            or not 0.0 <= self.gae_lambda <= 1.0
            or self.clip_eps <= 0
            or self.value_clip_eps < 0
            or self.vf_coef < 0
            or self.kl_beta < 0
            or self.learning_rate <= 0
            or self.critic_learning_rate <= 0
            or self.weight_decay < 0
            or self.max_grad_norm <= 0
            or not 0 <= self.warmup_ratio < 1
        ):
            raise ValueError("Invalid numeric range in PPOConfig")
        for name in (
            "kl_in_reward",
            "normalize_advantages",
            "gradient_checkpointing",
            "upload_checkpoint_weights",
            "optimizer_foreach",
            "ref_model_offload_to_cpu",
        ):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be a literal boolean")


def load_ppo_config(path: Path) -> PPOConfig:
    path = path.expanduser().resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["evaluation_config"] = (path.parent / raw["evaluation_config"]).resolve()
    raw["tracking_config"] = (
        (path.parent / raw["tracking_config"]).resolve()
        if raw.get("tracking_config")
        else None
    )
    raw["monitoring"] = SFTMonitoringConfig(**raw.get("monitoring", {}))
    return PPOConfig(path=path, **raw)


def _rollout_ppo_with_kv_cache(
    tokenizer: PreTrainedTokenizerBase,
    model: PreTrainedModel,
    prompts: list[str],
    config: PPOConfig,
    device: torch.device,
) -> list[list[dict[str, Any]]]:
    """与 GRPO 完全同口径的左填充在线批量采样（临时开 KV Cache + bf16）。"""
    was_training = model.training
    prev_use_cache = bool(getattr(model.config, "use_cache", False))
    if config.gradient_checkpointing:
        model.gradient_checkpointing_disable()
    model.config.use_cache = True
    model.eval()
    try:
        if device.type == "cuda":
            torch.cuda.empty_cache()
        with _autocast_context(device):
            return generate_grouped(
                tokenizer,
                model,
                prompts,
                max_new_tokens=config.max_new_tokens,
                num_samples=config.group_size,
                do_sample=True,
                temperature=config.temperature,
                top_p=config.top_p,
                top_k=config.top_k,
                include_token_ids=True,
            )
    finally:
        model.config.use_cache = prev_use_cache
        if config.gradient_checkpointing:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        if was_training:
            model.train()


@torch.no_grad()
def _compute_batch_old_logprobs_and_values(
    model: PreTrainedModel,
    value_head: ppo.ValueHead,
    sequences: list[tuple[list[int], list[int]]],
    *,
    max_sequence_length: int,
    temperature: float,
    device: torch.device,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], int]:
    """逐序列（micro_batch_size=1）单次无梯度前向同时算出 old_logprobs、old_values 与 valid_mask。"""
    was_training = model.training
    model.eval()
    value_head.eval()
    old_logps_list: list[torch.Tensor] = []
    old_values_list: list[torch.Tensor] = []
    masks_list: list[torch.Tensor] = []
    input_tokens = 0
    try:
        for prompt_ids, completion_ids in sequences:
            input_ids, attention_mask, labels = _build_sequence_tensors(
                prompt_ids,
                completion_ids,
                max_sequence_length=max_sequence_length,
                device=device,
            )
            input_tokens += int(input_ids.numel())
            with _autocast_context(device):
                logits, raw_values = ppo.forward_actor_critic(
                    model, value_head, input_ids, attention_mask
                )
            logps, valid_mask, _ = grpo.compute_per_token_logprobs(
                logits, labels, temperature=temperature, compute_entropy=False
            )
            del logits
            # shift 对齐：values[:, :-1] 表示发射动作 token 之前的状态价值 V(s_t)。
            shifted_values = raw_values[:, :-1]
            old_logps_list.append(
                logps.squeeze(0).detach().to(device="cpu", dtype=torch.float32)
            )
            old_values_list.append(
                shifted_values.squeeze(0).detach().to(device="cpu", dtype=torch.float32)
            )
            masks_list.append(valid_mask.squeeze(0).detach().to(device="cpu"))
    finally:
        if was_training:
            model.train()
            value_head.train()
    return old_logps_list, old_values_list, masks_list, input_tokens


def run_ppo(
    config: PPOConfig,
    output_dir: Path,
    *,
    dry_run: bool = False,
    limit: int | None = None,
    max_steps: int | None = None,
    model_loader: Callable[
        [Path], tuple[dict[str, Any], PreTrainedTokenizerBase, PreTrainedModel]
    ]
    | None = None,
    rollout_fn: Callable[
        [PreTrainedTokenizerBase, PreTrainedModel, list[str], PPOConfig, torch.device],
        list[list[dict[str, Any]]],
    ]
    | None = None,
) -> dict[str, Any]:
    """执行在线 PPO（Value Head + GAE）训练闭环并输出不可变记录与校验 checkpoint。"""
    ppo.require_ppo_core()
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("limit must be a positive integer")
    if max_steps is not None and (type(max_steps) is not int or max_steps < 1):
        raise ValueError("max_steps must be a positive integer")

    evaluation = load_evaluation_config(config.evaluation_config)
    verifier_config = load_verifier_config(evaluation.verifier_config)
    tracking = (
        load_forge_config(config.tracking_config) if config.tracking_config else None
    )
    initial_manifest = read_initial_manifest(evaluation.model_manifest)
    data_manifest, all_train_examples = load_training_split(evaluation.data_manifest)
    train_pool = all_train_examples[:limit] if limit is not None else all_train_examples

    planned_rollout_steps = max_steps if max_steps is not None else config.rollout_steps
    planned_optimizer_steps = planned_rollout_steps * config.num_iterations
    provisional = bool(limit is not None or max_steps is not None)

    fingerprints = {
        "training_config": sha256_file(config.path),
        "evaluation_config": sha256_file(config.evaluation_config),
        "data_manifest": sha256_file(evaluation.data_manifest),
        "initial_manifest": sha256_file(evaluation.model_manifest),
        "ppo_core": sha256_file(Path(ppo.__file__)),
        "ppo_training": sha256_file(Path(__file__)),
        "grpo_core": sha256_file(Path(grpo.__file__)),
        "sft_core": sha256_file(Path(sft.__file__)),
        "monitoring_implementation": sha256_file(Path(monitor_module.__file__)),
        "verifier_implementation": sha256_file(Path(verifier_module.__file__)),
        "backend_implementation": sha256_file(Path(hf_backend.__file__)),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = "ppo-prepare-" if dry_run else "ppo-train-"
    run_dir = Path(mkdtemp(prefix=prefix, dir=output_dir))

    preparation = {
        "mode": "ppo_preparation",
        "status": "prepared",
        "dry_run": dry_run,
        "algorithm": config.algorithm,
        "stage": config.stage,
        "provisional": provisional,
        "training_seed": config.training_seed,
        "training_parameters": {
            key: value
            for key, value in asdict(config).items()
            if key not in {"path", "evaluation_config", "tracking_config"}
        },
        "initial_model_id": initial_manifest["model_id"],
        "initial_revision": initial_manifest["revision"],
        "data_source": data_manifest["source"],
        "train_sha256": data_manifest["splits"]["train"]["sha256"],
        "validation_sha256": data_manifest["splits"]["validation"]["sha256"],
        "prompt_template": evaluation.prompt_template,
        "train_pool_examples": len(train_pool),
        "planned_rollout_steps": planned_rollout_steps,
        "planned_optimizer_steps": planned_optimizer_steps,
        "planned_total_rollouts": planned_rollout_steps
        * config.prompts_per_step
        * config.group_size,
        "fingerprints": fingerprints,
        "run_directory": str(run_dir),
    }
    _write_json(run_dir / "preparation.json", preparation)
    if dry_run:
        return preparation

    total_started = perf_counter()
    summary: dict[str, Any] = {
        "mode": "ppo_train",
        "status": "failed",
        "algorithm": config.algorithm,
        "stage": config.stage,
        "provisional": provisional,
        "training_seed": config.training_seed,
        "run_directory": str(run_dir),
        "preparation": "preparation.json",
        "planned_rollout_steps": planned_rollout_steps,
        "planned_optimizer_steps": planned_optimizer_steps,
        "rollout_steps_completed": 0,
        "optimizer_steps": 0,
        "rollout_generations_total": 0,
        "rollout_tokens_total": 0,
        "zero_variance_rollout_tokens_total": 0,
        "rollout_seconds_total": 0.0,
        "old_logprobs_seconds_total": 0.0,
        "ref_logprobs_seconds_total": 0.0,
        "policy_update_seconds_total": 0.0,
        "completed_compute_seconds": 0.0,
        "input_tokens_forward": 0,
        "supervised_tokens_forward": 0,
        "checkpoints": [],
        "cost_incomplete": False,
        "gradient_clipped_steps": 0,
        "nonfinite_loss_events": 0,
        "nonfinite_gradient_events": 0,
        "cost_scope": "all_online_rollouts_plus_old_value_ref_policy_forwards",
        "critic_architecture": "shared_backbone_l2norm_linear_value_head_fp32",
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "mixed_precision": "bf16_autocast_fp32_parameters",
        "reference_strategy": (
            "none_kl_beta_zero"
            if config.kl_beta == 0.0
            else (
                "frozen_fp32_autocast_cpu_offloaded"
                if config.ref_model_offload_to_cpu
                else "frozen_fp32_autocast_gpu_resident"
            )
        ),
        "fingerprints": fingerprints,
    }

    tracker: ForgeRun | None = None
    monitor: SFTMonitor | None = None
    model: PreTrainedModel | None = None
    ref_model: PreTrainedModel | None = None
    value_head: ppo.ValueHead | None = None
    failed = False
    phase = "tracking_setup"
    artifacts: dict[str, Path] = {
        "preparation.json": run_dir / "preparation.json",
        "metrics.jsonl": run_dir / "metrics.jsonl",
        "rollout_summary.jsonl": run_dir / "rollout_summary.jsonl",
    }

    loader = model_loader if model_loader is not None else load_initial
    sampler = rollout_fn if rollout_fn is not None else _rollout_ppo_with_kv_cache

    try:
        with (
            (run_dir / "metrics.jsonl").open("x", encoding="utf-8") as metrics_file,
            (run_dir / "rollout_summary.jsonl").open(
                "x", encoding="utf-8"
            ) as rollout_log_file,
        ):
            if tracking is not None and tracking.enabled:
                tracker = ForgeRun(
                    tracking,
                    stage=config.stage,
                    algorithm=config.algorithm,
                    job_type="train",
                    dataset=f"gsm8k-online-s{planned_rollout_steps}x{config.prompts_per_step}x{config.group_size}",
                    run_id=None,
                    run_config={
                        **preparation,
                        "limit": limit,
                        "max_steps": max_steps,
                    },
                    output_dir=run_dir / "forge",
                )
                summary.update(forge_run_id=tracker.run.id, forge_run_url=tracker.url)

            phase = "model_load"
            random.seed(config.training_seed)
            torch.manual_seed(config.training_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(config.training_seed)

            _, tokenizer, model = loader(evaluation.model_manifest)
            device = next(model.parameters()).device
            model.float()
            model.config.use_cache = False

            hidden_size = int(model.config.hidden_size)
            value_head = ppo.ValueHead(hidden_size).to(device=device)

            pad_id = (
                tokenizer.pad_token_id
                if tokenizer.pad_token_id is not None
                else tokenizer.eos_token_id
            )
            if pad_id is None:
                raise ValueError("Tokenizer must define pad_token_id or eos_token_id")

            phase = "monitoring_setup"
            monitor = SFTMonitor(
                config.monitoring,
                evaluation,
                tokenizer,
                run_dir,
                max_sequence_length=config.max_sequence_length,
                pad_id=int(pad_id),
            )
            artifacts.update(
                {
                    "validation.jsonl": monitor.validation_path,
                    "diagnostic_samples.jsonl": monitor.samples_path,
                }
            )

            if config.kl_beta > 0.0:
                phase = "ref_model_setup"
                ref_model = _create_frozen_ref_model(
                    model,
                    device=device,
                    offload_to_cpu=config.ref_model_offload_to_cpu,
                )

            if config.gradient_checkpointing:
                model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            model.train()
            value_head.train()

            # 双学习率参数组：主干 Actor 用温和 lr=1e-6，L2 归一化 Value Head 用更高 lr 平滑拟合。
            actor_params = list(model.parameters())
            critic_params = list(value_head.parameters())
            optimizer = torch.optim.AdamW(
                [
                    {
                        "params": actor_params,
                        "lr": config.learning_rate,
                        "weight_decay": config.weight_decay,
                    },
                    {
                        "params": critic_params,
                        "lr": config.critic_learning_rate,
                        "weight_decay": 0.0,
                    },
                ],
                foreach=config.optimizer_foreach,
            )
            warmup_steps = int(planned_optimizer_steps * config.warmup_ratio)
            scheduler = torch.optim.lr_scheduler.LambdaLR(
                optimizer,
                lambda step: _lr_multiplier(
                    step, planned_optimizer_steps, warmup_steps
                ),
            )

            summary.update(
                device_name=(
                    torch.cuda.get_device_name(device)
                    if device.type == "cuda"
                    else str(device)
                ),
                cuda_runtime=torch.version.cuda,
                parameter_dtype=str(next(model.parameters()).dtype),
                parameters=sum(p.numel() for p in actor_params),
                value_head_parameters=sum(p.numel() for p in critic_params),
            )
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            if config.monitoring.evaluate_on_start:
                phase = "monitoring_start"
                start_metrics = monitor.run(model, step=0)
                if start_metrics and tracker is not None:
                    tracker.log_metrics(start_metrics, step=0)

            prompt_schedule = _make_prompt_schedule(
                train_pool,
                total_prompts_needed=planned_rollout_steps * config.prompts_per_step,
                seed=config.training_seed,
            )

            phase = "training"
            optimizer_step = 0
            last_metrics: dict[str, Any] = {}

            for rollout_step in range(1, planned_rollout_steps + 1):
                step_started = perf_counter()
                batch_examples = prompt_schedule[
                    (rollout_step - 1) * config.prompts_per_step : rollout_step
                    * config.prompts_per_step
                ]
                rendered_prompts = [
                    render_prompt(evaluation.prompt_template, ex["question"])
                    for ex in batch_examples
                ]
                prompt_token_lists = [
                    _encode_prompt_ids(tokenizer, prompt) for prompt in rendered_prompts
                ]

                # 1) 在线批量左填充 Rollout
                _synchronize(device)
                rollout_t0 = perf_counter()
                grouped_generations = sampler(
                    tokenizer, model, rendered_prompts, config, device
                )
                _synchronize(device)
                rollout_seconds = perf_counter() - rollout_t0

                # 2) 规则验证器打分 + 完整成本统计（同时记录与 GRPO 对照的组方差分布）
                outcome_rewards_flat: list[float] = []
                rewards_matrix: list[list[float]] = []
                sequences: list[tuple[list[int], list[int]]] = []
                outcome_counts = {
                    "correct": 0,
                    "incorrect": 0,
                    "format_failure": 0,
                    "parse_failure": 0,
                    "truncated": 0,
                }
                correct_lengths: list[int] = []
                wrong_lengths: list[int] = []
                all_lengths: list[int] = []
                group_token_totals: list[int] = []
                rollout_step_records: list[dict[str, Any]] = []

                for ex, p_ids, group_items in zip(
                    batch_examples,
                    prompt_token_lists,
                    grouped_generations,
                    strict=True,
                ):
                    group_rewards: list[float] = []
                    group_tokens = 0
                    for item in group_items:
                        ver = verify_response(
                            item["generated_text"],
                            ex["answer"],
                            config=verifier_config,
                            truncated=bool(item["truncated"]),
                        )
                        reward_val = float(ver.reward)
                        outcome_counts[str(ver.outcome)] += 1
                        comp_ids = [int(t) for t in item["completion_token_ids"]]
                        gen_len = len(comp_ids)
                        group_tokens += gen_len
                        all_lengths.append(gen_len)
                        if reward_val > 0.5:
                            correct_lengths.append(gen_len)
                        else:
                            wrong_lengths.append(gen_len)
                        group_rewards.append(reward_val)
                        outcome_rewards_flat.append(reward_val)
                        sequences.append((p_ids, comp_ids))
                    rewards_matrix.append(group_rewards)
                    group_token_totals.append(group_tokens)
                    rollout_step_records.append(
                        {
                            "rollout_step": rollout_step,
                            "question_id": ex["id"],
                            "correct_count": int(sum(r > 0.5 for r in group_rewards)),
                            "group_size": len(group_rewards),
                            "group_tokens": group_tokens,
                        }
                    )

                # 记录组方差统计便于直接与 GRPO 对比（注：PPO 不会把零方差组优势置零）。
                all_correct_groups = sum(
                    1 for g in rewards_matrix if all(r > 0.5 for r in g)
                )
                all_wrong_groups = sum(
                    1 for g in rewards_matrix if all(r <= 0.5 for r in g)
                )
                zero_var_flags = [(max(g) - min(g)) == 0.0 for g in rewards_matrix]
                mixed_groups = len(rewards_matrix) - sum(zero_var_flags)

                step_rollout_tokens = sum(group_token_totals)
                step_zero_var_tokens = sum(
                    tok
                    for tok, is_zv in zip(
                        group_token_totals, zero_var_flags, strict=True
                    )
                    if is_zv
                )
                summary["rollout_generations_total"] += len(sequences)
                summary["rollout_tokens_total"] += step_rollout_tokens
                summary["zero_variance_rollout_tokens_total"] += step_zero_var_tokens
                summary["rollout_seconds_total"] += rollout_seconds

                for rec in rollout_step_records:
                    rollout_log_file.write(json.dumps(rec, ensure_ascii=False) + "\n")
                rollout_log_file.flush()

                # 3) 采样快照：单次前向同时算 old_logprobs 与 old_values（micro_batch_size=1）
                _synchronize(device)
                old_t0 = perf_counter()
                old_logps_list, old_values_list, masks_list, old_in_toks = (
                    _compute_batch_old_logprobs_and_values(
                        model,
                        value_head,
                        sequences,
                        max_sequence_length=config.max_sequence_length,
                        temperature=config.temperature,
                        device=device,
                    )
                )
                _synchronize(device)
                old_seconds = perf_counter() - old_t0
                summary["old_logprobs_seconds_total"] += old_seconds
                summary["input_tokens_forward"] += old_in_toks

                # 4) 冻结参考模型 ref_logprobs（与 GRPO 完全同口径 FP32 卸载 CPU）
                ref_logps_list: list[torch.Tensor] | None = None
                ref_seconds = 0.0
                if ref_model is not None and config.kl_beta > 0.0:
                    _synchronize(device)
                    ref_t0 = perf_counter()
                    if config.ref_model_offload_to_cpu and device.type == "cuda":
                        torch.cuda.empty_cache()
                        ref_model.to(device)
                    try:
                        ref_logps_list, ref_in_toks = _compute_batch_logprobs_no_grad(
                            ref_model,
                            sequences,
                            max_sequence_length=config.max_sequence_length,
                            temperature=config.temperature,
                            device=device,
                        )
                    finally:
                        if config.ref_model_offload_to_cpu and device.type == "cuda":
                            ref_model.to("cpu")
                            torch.cuda.empty_cache()
                    _synchronize(device)
                    ref_seconds = perf_counter() - ref_t0
                    summary["ref_logprobs_seconds_total"] += ref_seconds
                    summary["input_tokens_forward"] += ref_in_toks

                # 5) 逐序列反向递推 GAE 优势与回报目标，并在批内所有有效回答 token 上白化优势
                raw_adv_list: list[torch.Tensor] = []
                returns_list: list[torch.Tensor] = []
                valid_old_vals_all: list[torch.Tensor] = []
                valid_returns_all: list[torch.Tensor] = []
                kl_in_rew_beta = config.kl_beta if config.kl_in_reward else 0.0
                kl_in_loss_beta = 0.0 if config.kl_in_reward else config.kl_beta

                for seq_idx, outcome_r in enumerate(outcome_rewards_flat):
                    m_2d = masks_list[seq_idx].unsqueeze(0)
                    v_2d = old_values_list[seq_idx].unsqueeze(0)
                    old_lp_2d = old_logps_list[seq_idx].unsqueeze(0)
                    ref_lp_2d = (
                        ref_logps_list[seq_idx].unsqueeze(0)
                        if ref_logps_list is not None
                        else None
                    )
                    tok_rew = ppo.build_token_rewards(
                        torch.tensor([outcome_r], dtype=torch.float32),
                        m_2d,
                        old_logprobs=old_lp_2d,
                        ref_logprobs=ref_lp_2d,
                        kl_beta_in_reward=kl_in_rew_beta,
                    )
                    adv_2d, ret_2d = ppo.compute_gae_advantages(
                        tok_rew,
                        v_2d,
                        m_2d,
                        gamma=config.gamma,
                        lam=config.gae_lambda,
                    )
                    raw_adv_list.append(adv_2d.squeeze(0))
                    returns_list.append(ret_2d.squeeze(0))
                    m_bool = masks_list[seq_idx].bool()
                    valid_old_vals_all.append(old_values_list[seq_idx][m_bool])
                    valid_returns_all.append(ret_2d.squeeze(0)[m_bool])

                all_old_vals_cat = torch.cat(valid_old_vals_all)
                all_returns_cat = torch.cat(valid_returns_all)
                explained_variance = ppo.compute_explained_variance(
                    all_old_vals_cat, all_returns_cat
                )
                value_mean = float(all_old_vals_cat.mean().item())
                value_std = float(all_old_vals_cat.std(unbiased=False).item())
                return_mean = float(all_returns_cat.mean().item())

                if config.normalize_advantages:
                    adv_list, raw_adv_mean, raw_adv_std = ppo.whiten_masked_advantages(
                        raw_adv_list, masks_list
                    )
                else:
                    adv_list = raw_adv_list
                    all_raw_adv = torch.cat(
                        [
                            a[m.bool()]
                            for a, m in zip(raw_adv_list, masks_list, strict=True)
                        ]
                    )
                    raw_adv_mean = float(all_raw_adv.mean().item())
                    raw_adv_std = float(all_raw_adv.std(unbiased=False).item())

                # 6) 执行 num_iterations 轮 PPO Actor-Critic 联合更新（逐条按 token 占比精确累积）
                total_batch_resp_tokens = sum(int(m.sum().item()) for m in masks_list)
                model.train()
                value_head.train()
                update_seconds = 0.0
                iter_losses: list[float] = []
                iter_pg_losses: list[float] = []
                iter_vf_losses: list[float] = []
                iter_kls: list[float] = []
                iter_clip_fracs: list[float] = []
                iter_vf_clip_fracs: list[float] = []
                iter_ratio_means: list[float] = []
                iter_ratio_maxs: list[float] = []
                iter_ratio_mins: list[float] = []
                iter_approx_kls: list[float] = []
                iter_entropies: list[float] = []
                iter_actor_grad_norms: list[float] = []
                iter_critic_grad_norms: list[float] = []
                iter_grad_norms: list[float] = []

                for _iter_idx in range(config.num_iterations):
                    _synchronize(device)
                    upd_t0 = perf_counter()
                    optimizer.zero_grad(set_to_none=True)

                    loss_acc = 0.0
                    pg_acc = 0.0
                    vf_acc = 0.0
                    kl_weighted_sum = 0.0
                    clip_weighted_sum = 0.0
                    vf_clip_weighted_sum = 0.0
                    ratio_weighted_sum = 0.0
                    approx_kl_weighted_sum = 0.0
                    entropy_weighted_sum = 0.0
                    tok_total = 0
                    r_max = float("-inf")
                    r_min = float("inf")
                    nonfinite_loss = False

                    for seq_idx, (p_ids, comp_ids) in enumerate(sequences):
                        input_ids, attention_mask, labels = _build_sequence_tensors(
                            p_ids,
                            comp_ids,
                            max_sequence_length=config.max_sequence_length,
                            device=device,
                        )
                        summary["input_tokens_forward"] += int(input_ids.numel())
                        with _autocast_context(device):
                            logits, raw_values = ppo.forward_actor_critic(
                                model, value_head, input_ids, attention_mask
                            )
                        policy_lp, valid_mask, entropy = (
                            grpo.compute_per_token_logprobs(
                                logits,
                                labels,
                                temperature=config.temperature,
                                compute_entropy=True,
                            )
                        )
                        del logits
                        shifted_values = raw_values[:, :-1]
                        seq_toks = int(valid_mask.sum().item())
                        summary["supervised_tokens_forward"] += seq_toks

                        old_lp = old_logps_list[seq_idx].unsqueeze(0).to(device)
                        old_val = old_values_list[seq_idx].unsqueeze(0).to(device)
                        ref_lp = (
                            ref_logps_list[seq_idx].unsqueeze(0).to(device)
                            if ref_logps_list is not None
                            else None
                        )
                        adv_t = adv_list[seq_idx].unsqueeze(0).to(device)
                        ret_t = returns_list[seq_idx].unsqueeze(0).to(device)

                        seq_loss, seq_metrics = ppo.compute_ppo_loss(
                            policy_lp,
                            old_lp,
                            shifted_values,
                            old_val,
                            valid_mask,
                            adv_t,
                            ret_t,
                            ref_logprobs=ref_lp,
                            clip_eps=config.clip_eps,
                            value_clip_eps=config.value_clip_eps,
                            vf_coef=config.vf_coef,
                            kl_beta=kl_in_loss_beta,
                        )
                        if not torch.isfinite(seq_loss).item():
                            nonfinite_loss = True
                            summary["nonfinite_loss_events"] += 1
                            break

                        weight = seq_toks / float(max(1, total_batch_resp_tokens))
                        (seq_loss * weight).backward()

                        loss_acc += seq_metrics["loss"] * weight
                        pg_acc += seq_metrics["pg_loss"] * weight
                        vf_acc += seq_metrics["value_loss"] * weight
                        kl_weighted_sum += seq_metrics["kl_mean"] * seq_toks
                        clip_weighted_sum += seq_metrics["clip_fraction"] * seq_toks
                        vf_clip_weighted_sum += (
                            seq_metrics["value_clip_fraction"] * seq_toks
                        )
                        ratio_weighted_sum += seq_metrics["ratio_mean"] * seq_toks
                        approx_kl_weighted_sum += (
                            seq_metrics["approx_kl_old_new"] * seq_toks
                        )
                        if entropy is not None:
                            entropy_weighted_sum += float(
                                (entropy * valid_mask.float()).sum().item()
                            )
                        tok_total += seq_toks
                        r_max = max(r_max, seq_metrics["ratio_max"])
                        r_min = min(r_min, seq_metrics["ratio_min"])

                    if nonfinite_loss:
                        optimizer.zero_grad(set_to_none=True)
                        raise RuntimeError("Non-finite PPO loss detected")

                    # 对 Actor 主干与 Critic Value Head 分别裁剪梯度，防止价值头初期梯度压榨 Actor 更新步长。
                    actor_grad_norm = float(
                        torch.nn.utils.clip_grad_norm_(
                            actor_params, config.max_grad_norm
                        ).item()
                    )
                    critic_grad_norm = float(
                        torch.nn.utils.clip_grad_norm_(
                            critic_params, config.max_grad_norm
                        ).item()
                    )
                    grad_norm = math.hypot(actor_grad_norm, critic_grad_norm)
                    if not (
                        math.isfinite(actor_grad_norm)
                        and math.isfinite(critic_grad_norm)
                    ):
                        summary["nonfinite_gradient_events"] += 1
                        optimizer.zero_grad(set_to_none=True)
                        raise RuntimeError("Non-finite PPO gradient norm detected")

                    optimizer.step()
                    # 更新完立即释放 ~2 GiB 梯度显存，避免在下一轮 Rollout 与 ref_model 搬上 GPU 时叠加峰值。
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()
                    optimizer_step += 1
                    summary["optimizer_steps"] = optimizer_step
                    if (
                        actor_grad_norm > config.max_grad_norm
                        or critic_grad_norm > config.max_grad_norm
                    ):
                        summary["gradient_clipped_steps"] += 1

                    _synchronize(device)
                    iter_sec = perf_counter() - upd_t0
                    update_seconds += iter_sec
                    summary["policy_update_seconds_total"] += iter_sec

                    iter_losses.append(loss_acc)
                    iter_pg_losses.append(pg_acc)
                    iter_vf_losses.append(vf_acc)
                    iter_kls.append(kl_weighted_sum / max(1, tok_total))
                    iter_clip_fracs.append(clip_weighted_sum / max(1, tok_total))
                    iter_vf_clip_fracs.append(vf_clip_weighted_sum / max(1, tok_total))
                    iter_ratio_means.append(ratio_weighted_sum / max(1, tok_total))
                    iter_ratio_maxs.append(r_max)
                    iter_ratio_mins.append(r_min)
                    iter_approx_kls.append(approx_kl_weighted_sum / max(1, tok_total))
                    iter_entropies.append(entropy_weighted_sum / max(1, tok_total))
                    iter_actor_grad_norms.append(actor_grad_norm)
                    iter_critic_grad_norms.append(critic_grad_norm)
                    iter_grad_norms.append(grad_norm)

                summary["rollout_steps_completed"] = rollout_step
                summary["completed_compute_seconds"] = (
                    summary["rollout_seconds_total"]
                    + summary["old_logprobs_seconds_total"]
                    + summary["ref_logprobs_seconds_total"]
                    + summary["policy_update_seconds_total"]
                )
                total_gens = len(sequences)
                mean_reward = sum(outcome_rewards_flat) / max(1, total_gens)
                step_metrics: dict[str, Any] = {
                    "train/rollout_step": rollout_step,
                    "train/optimizer_step": optimizer_step,
                    "train/reward_mean": mean_reward,
                    "train/effective_group_fraction": mixed_groups
                    / max(1, len(rewards_matrix)),
                    "train/zero_variance_group_fraction": sum(zero_var_flags)
                    / max(1, len(rewards_matrix)),
                    "train/all_correct_groups": all_correct_groups,
                    "train/all_wrong_groups": all_wrong_groups,
                    "train/mixed_groups": mixed_groups,
                    "train/incorrect_rate": outcome_counts["incorrect"] / total_gens,
                    "train/format_failure_rate": outcome_counts["format_failure"]
                    / total_gens,
                    "train/parse_failure_rate": outcome_counts["parse_failure"]
                    / total_gens,
                    "train/truncated_rate": outcome_counts["truncated"] / total_gens,
                    "train/mean_response_tokens": sum(all_lengths) / max(1, total_gens),
                    "train/mean_correct_response_tokens": (
                        sum(correct_lengths) / len(correct_lengths)
                        if correct_lengths
                        else None
                    ),
                    "train/mean_wrong_response_tokens": (
                        sum(wrong_lengths) / len(wrong_lengths)
                        if wrong_lengths
                        else None
                    ),
                    "train/explained_variance": explained_variance,
                    "train/value_mean": value_mean,
                    "train/value_std": value_std,
                    "train/return_mean": return_mean,
                    "train/raw_advantage_mean": raw_adv_mean,
                    "train/raw_advantage_std": raw_adv_std,
                    "train/learning_rate": float(optimizer.param_groups[0]["lr"]),
                    "train/critic_learning_rate": float(
                        optimizer.param_groups[1]["lr"]
                    ),
                    "train/loss": sum(iter_losses) / len(iter_losses),
                    "train/pg_loss": sum(iter_pg_losses) / len(iter_pg_losses),
                    "train/value_loss": sum(iter_vf_losses) / len(iter_vf_losses),
                    "train/kl_mean": sum(iter_kls) / len(iter_kls),
                    "train/clip_fraction": sum(iter_clip_fracs) / len(iter_clip_fracs),
                    "train/value_clip_fraction": sum(iter_vf_clip_fracs)
                    / len(iter_vf_clip_fracs),
                    "train/ratio_mean": sum(iter_ratio_means) / len(iter_ratio_means),
                    "train/ratio_max": max(iter_ratio_maxs),
                    "train/ratio_min": min(iter_ratio_mins),
                    "train/approx_kl_old_new": sum(iter_approx_kls)
                    / len(iter_approx_kls),
                    "train/policy_entropy": sum(iter_entropies) / len(iter_entropies),
                    "train/actor_grad_norm": sum(iter_actor_grad_norms)
                    / len(iter_actor_grad_norms),
                    "train/critic_grad_norm": sum(iter_critic_grad_norms)
                    / len(iter_critic_grad_norms),
                    "train/gradient_norm": sum(iter_grad_norms) / len(iter_grad_norms),
                    "train/gradient_clipped": int(
                        any(g > config.max_grad_norm for g in iter_actor_grad_norms)
                        or any(g > config.max_grad_norm for g in iter_critic_grad_norms)
                    ),
                    "time/rollout_seconds": rollout_seconds,
                    "time/old_logprobs_seconds": old_seconds,
                    "time/ref_logprobs_seconds": ref_seconds,
                    "time/policy_update_seconds": update_seconds,
                    "time/step_work_seconds": perf_counter() - step_started,
                    "time/elapsed_seconds": perf_counter() - total_started,
                    "cost/rollout_generations": summary["rollout_generations_total"],
                    "cost/rollout_tokens": summary["rollout_tokens_total"],
                    "cost/zero_variance_rollout_tokens": summary[
                        "zero_variance_rollout_tokens_total"
                    ],
                    "cost/rollout_seconds": summary["rollout_seconds_total"],
                    "cost/input_tokens": summary["input_tokens_forward"],
                    "cost/supervised_tokens": summary["supervised_tokens_forward"],
                    "health/nonfinite_loss_events": summary["nonfinite_loss_events"],
                    "health/nonfinite_gradient_events": summary[
                        "nonfinite_gradient_events"
                    ],
                }
                step_metrics.update(system_metrics(run_dir, device))

                is_final = rollout_step == planned_rollout_steps
                monitor_metrics = monitor.run(model, step=rollout_step, final=is_final)
                if monitor_metrics:
                    step_metrics.update(monitor_metrics)

                metrics_file.write(json.dumps(step_metrics, ensure_ascii=False) + "\n")
                metrics_file.flush()
                if tracker is not None:
                    tracker.log_metrics(
                        {
                            k: v
                            for k, v in step_metrics.items()
                            if isinstance(v, (int, float))
                        },
                        step=rollout_step,
                    )
                last_metrics = step_metrics

                should_save = is_final or (
                    config.checkpoint_every_steps > 0
                    and rollout_step % config.checkpoint_every_steps == 0
                )
                if should_save and optimizer_step >= 1:
                    expected_rel = (
                        f"checkpoints/step-{optimizer_step:06d}/checkpoint.json"
                    )
                    if expected_rel not in summary["checkpoints"]:
                        phase = "checkpointing"
                        ckpt_manifest = save_checkpoint(
                            model,
                            tokenizer,
                            run_dir,
                            step=optimizer_step,
                            provenance={
                                **preparation,
                                "rollout_step": rollout_step,
                                "optimizer_step": optimizer_step,
                                "forge_training_run_id": summary.get("forge_run_id"),
                                "forge_training_run_url": summary.get("forge_run_url"),
                            },
                        )
                        # Value Head 权重保存在 run_dir/value_heads/ 下，避免向标准 HF checkpoint 目录写入未登记文件破坏 SHA-256 校验。
                        vh_dir = run_dir / "value_heads"
                        vh_dir.mkdir(parents=True, exist_ok=True)
                        torch.save(
                            value_head.state_dict(),
                            vh_dir / f"step-{optimizer_step:06d}.pt",
                        )
                        rel = str(ckpt_manifest.relative_to(run_dir))
                        summary["checkpoints"].append(rel)
                        summary["final_checkpoint"] = str(
                            ckpt_manifest.parent.relative_to(run_dir)
                        )
                        phase = "training"

            summary["last_completed_step_metrics"] = last_metrics
            summary["elapsed_seconds"] = perf_counter() - total_started
            summary["status"] = "completed"
    except BaseException as error:
        failed = True
        summary["status"] = "failed"
        summary["failed_phase"] = phase
        summary["error_type"] = type(error).__name__
        summary["error_message"] = str(error)
        summary["elapsed_seconds"] = perf_counter() - total_started
        raise
    finally:
        if monitor is not None:
            summary.update(monitor.totals)
            summary["last_validation_metrics"] = monitor.last_metrics
            summary["cost_incomplete"] = (
                summary["cost_incomplete"]
                or monitor.totals["monitoring_cost_incomplete"]
            )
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
                tracker.finish_training(
                    summary,
                    {name: path for name, path in artifacts.items() if path.exists()},
                )
                _write_json(
                    run_dir / "tracking.json", {"status": "synced", "url": tracker.url}
                )
            except Exception as exc:
                try:
                    tracker.close(exit_code=1)
                except Exception:  # noqa: BLE001
                    warnings.warn(
                        "Forge close failed; local records are preserved",
                        stacklevel=2,
                    )
                _write_json(
                    run_dir / "tracking.json",
                    {"status": "failed", "error_type": type(exc).__name__},
                )
                if not failed:
                    raise
                warnings.warn(
                    f"Forge final sync failed cleanly after local save: {exc}",
                    stacklevel=2,
                )
        if ref_model is not None:
            del ref_model
        if value_head is not None:
            del value_head
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return summary
