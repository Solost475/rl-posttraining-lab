"""单卡在线 RL（GRPO / RLOO / Dr.GRPO）训练闭环。

设计要点（针对单张 16GB RTX 5070 Ti 优化）：
1. 采样阶段（Rollout）临时关闭 gradient checkpointing、开启 KV Cache（``use_cache=True``），
   并在 CUDA 上启用 bf16 autocast 复用 ``generate_grouped`` 批量左填充高速生成；
   生成结束后立即恢复 ``use_cache=False`` 与 gradient checkpointing 进入训练。
2. 逐序列 ``micro_batch_size = 1`` 计算 ``old_logprobs``、``ref_logprobs`` 与策略反传：
   既彻底避免大词表 ``[B, T, 151936]`` 显存峰值，又消除不同 padding 长度带来的 bf16 GEMM 舍入差，
   保证每批 rollout 的第 1 次更新严格满足 ``ratio == 1.0``、``approx_kl == 0.0``。
3. 参考模型显存卸载（``ref_model_offload_to_cpu = True``）：
   当 ``kl_beta > 0`` 时，冻结的 bf16 参考模型平时驻留 CPU 内存（仅约 1 GB），
   仅在每步计算 ``ref_logprobs`` 时短暂搬上 GPU 并在反传前移回 CPU，避免单卡 OOM；
   当 ``kl_beta == 0`` 时根本不加载参考模型。
4. 完整成本口径：全对/全错零方差组的生成 token 与耗时全部计入 ``cost/rollout_tokens``
   及 ``cost/zero_variance_rollout_tokens``，绝不隐瞒采样开销。
"""

from __future__ import annotations

import copy
import json
import math
import random
import warnings
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter
from typing import Any

import torch
import transformers
import yaml
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from algos import grpo, sft
from algos.grpo import (
    VALID_ADVANTAGE_MODES,
    VALID_LENGTH_NORM_MODES,
    VALID_UPDATE_SIGNS,
    AdvantageMode,
    LengthNormMode,
    UpdateSigns,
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

VALID_RL_ALGORITHMS = frozenset({"GRPO", "Dr.GRPO", "RLOO", "DAPO", "DAPO-KL"})


@dataclass(frozen=True)
class GRPOConfig:
    path: Path
    evaluation_config: Path
    tracking_config: Path | None
    stage: str
    algorithm: str
    training_seed: int
    # 在线 Rollout 参数
    prompts_per_step: int
    group_size: int
    rollout_steps: int
    max_new_tokens: int
    temperature: float
    top_p: float
    top_k: int
    # 算法与消融开关（统一支撑 GRPO / RLOO / Dr.GRPO / E2 / E4）
    advantage_mode: AdvantageMode
    use_std_norm: bool
    length_norm: LengthNormMode
    update_signs: UpdateSigns
    filter_zero_variance: bool
    clip_eps: float
    kl_beta: float
    num_iterations: int
    # 优化器与单卡显存参数
    learning_rate: float
    max_sequence_length: int
    weight_decay: float
    max_grad_norm: float
    warmup_ratio: float
    gradient_checkpointing: bool
    checkpoint_every_steps: int
    upload_checkpoint_weights: bool
    optimizer_foreach: bool = False
    ref_model_offload_to_cpu: bool = True
    clip_eps_high: float | None = None
    dynamic_sampling: bool = False
    monitoring: SFTMonitoringConfig = field(default_factory=SFTMonitoringConfig)

    def __post_init__(self) -> None:
        if self.algorithm not in VALID_RL_ALGORITHMS:
            raise ValueError(f"algorithm must be one of {sorted(VALID_RL_ALGORITHMS)}")
        if not isinstance(self.stage, str) or not self.stage:
            raise ValueError("stage must be nonempty")
        if type(self.training_seed) is not int or not 0 <= self.training_seed < 2**32:
            raise ValueError("training_seed must be an integer in [0, 2**32)")
        for name in (
            "prompts_per_step",
            "rollout_steps",
            "max_new_tokens",
            "num_iterations",
            "max_sequence_length",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.group_size) is not int or self.group_size < 2:
            raise ValueError("group_size must be an integer >= 2")
        if type(self.top_k) is not int or self.top_k < 0:
            raise ValueError("top_k must be a nonnegative integer")
        if (
            type(self.checkpoint_every_steps) is not int
            or self.checkpoint_every_steps < 0
        ):
            raise ValueError("checkpoint_every_steps must be nonnegative")
        if self.advantage_mode not in VALID_ADVANTAGE_MODES:
            raise ValueError(f"Unsupported advantage_mode: {self.advantage_mode!r}")
        if self.length_norm not in VALID_LENGTH_NORM_MODES:
            raise ValueError(f"Unsupported length_norm: {self.length_norm!r}")
        if self.update_signs not in VALID_UPDATE_SIGNS:
            raise ValueError(f"Unsupported update_signs: {self.update_signs!r}")
        for name in (
            "temperature",
            "top_p",
            "clip_eps",
            "kl_beta",
            "learning_rate",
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
            or self.clip_eps <= 0
            or self.kl_beta < 0
            or self.learning_rate <= 0
            or self.weight_decay < 0
            or self.max_grad_norm <= 0
            or not 0 <= self.warmup_ratio < 1
        ):
            raise ValueError("Invalid numeric range in GRPOConfig")
        if self.clip_eps_high is not None and (
            type(self.clip_eps_high) not in (int, float)
            or not math.isfinite(self.clip_eps_high)
            or self.clip_eps_high <= 0
        ):
            raise ValueError("clip_eps_high must be a finite positive number or None")
        for name in (
            "use_std_norm",
            "filter_zero_variance",
            "dynamic_sampling",
            "gradient_checkpointing",
            "upload_checkpoint_weights",
            "optimizer_foreach",
            "ref_model_offload_to_cpu",
        ):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be a literal boolean")


def load_grpo_config(path: Path) -> GRPOConfig:
    path = path.expanduser().resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["evaluation_config"] = (path.parent / raw["evaluation_config"]).resolve()
    raw["tracking_config"] = (
        (path.parent / raw["tracking_config"]).resolve()
        if raw.get("tracking_config")
        else None
    )
    raw["monitoring"] = SFTMonitoringConfig(**raw.get("monitoring", {}))
    return GRPOConfig(path=path, **raw)


def _write_json(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _autocast_context(device: torch.device) -> Any:
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def _lr_multiplier(step: int, total_steps: int, warmup_steps: int) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))


def _encode_prompt_ids(tokenizer: PreTrainedTokenizerBase, prompt: str) -> list[int]:
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=False,
    )
    if not ids:
        raise ValueError("Tokenized chat prompt cannot be empty")
    return [int(tok) for tok in ids]


def _build_sequence_tensors(
    prompt_ids: list[int],
    completion_ids: list[int],
    *,
    max_sequence_length: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """拼装单条 (prompt + completion) 序列与严格按位置构造的回答区 labels。"""
    if not completion_ids:
        raise ValueError("Completion must contain at least one token")
    full_ids = prompt_ids + completion_ids
    if len(full_ids) > max_sequence_length:
        # 极端长题保护：截断回答末尾以防越界，同时保证至少保留 1 个回答目标 token。
        if len(prompt_ids) >= max_sequence_length:
            raise ValueError("Prompt length exceeds max_sequence_length")
        full_ids = full_ids[:max_sequence_length]

    input_ids = torch.tensor([full_ids], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)
    prompt_lengths = torch.tensor([len(prompt_ids)], dtype=torch.long, device=device)
    labels = sft.build_response_labels(input_ids, attention_mask, prompt_lengths)
    return input_ids, attention_mask, labels


@torch.no_grad()
def _compute_batch_logprobs_no_grad(
    model: PreTrainedModel,
    sequences: list[tuple[list[int], list[int]]],
    *,
    max_sequence_length: int,
    temperature: float,
    device: torch.device,
) -> tuple[list[torch.Tensor], int]:
    """逐条（micro_batch_size=1）无梯度前向计算逐 token logprobs，消除 padding 舍入漂移。"""
    was_training = model.training
    model.eval()
    results: list[torch.Tensor] = []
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
                logits = model(
                    input_ids=input_ids, attention_mask=attention_mask
                ).logits
            logps, _, _ = grpo.compute_per_token_logprobs(
                logits, labels, temperature=temperature, compute_entropy=False
            )
            # 缓存为 CPU float32，避免多条序列占满 GPU 显存。
            results.append(
                logps.squeeze(0).detach().to(device="cpu", dtype=torch.float32)
            )
    finally:
        if was_training:
            model.train()
    return results, input_tokens


def _rollout_with_kv_cache(
    tokenizer: PreTrainedTokenizerBase,
    model: PreTrainedModel,
    prompts: list[str],
    config: GRPOConfig,
    device: torch.device,
) -> list[list[dict[str, Any]]]:
    """采样阶段临时关闭 gradient checkpointing、开启 KV Cache 与 bf16 autocast。"""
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


def _create_frozen_ref_model(
    policy_model: PreTrainedModel,
    *,
    device: torch.device,
    offload_to_cpu: bool,
) -> PreTrainedModel:
    """从初始策略权重克隆冻结参考模型（与 policy 同为 FP32 权重 + bf16 autocast，消除首步假 KL 漂移）。

    实测在 Qwen2.5 上：若 ref 存为纯 bf16 权重而 policy 为 FP32 权重 + bf16 autocast，
    embedding / 残差连接精度差异会导致单 token logp 偏差高达 0.11、首步假 KL ≈ 0.001；
    保持 ref 同为 FP32 权重并卸载到 CPU 内存（仅约 2 GB RAM），反传期零额外显存占用且首步 KL 精确为 0.0。
    """
    ref_device = torch.device("cpu") if offload_to_cpu else device
    ref_model = copy.deepcopy(policy_model).to(device=ref_device, dtype=torch.float32)
    ref_model.config.use_cache = False
    ref_model.eval()
    for param in ref_model.parameters():
        param.requires_grad_(False)
    return ref_model


def _make_prompt_schedule(
    examples: list[dict[str, Any]],
    *,
    total_prompts_needed: int,
    seed: int,
) -> list[dict[str, Any]]:
    """按固定种子循环洗牌题库，支持小集过拟合预检（多轮重复）与正式训练。"""
    if not examples:
        raise ValueError("Training examples cannot be empty")
    rng = random.Random(seed)
    scheduled: list[dict[str, Any]] = []
    while len(scheduled) < total_prompts_needed:
        epoch_copy = list(examples)
        rng.shuffle(epoch_copy)
        scheduled.extend(epoch_copy)
    return scheduled[:total_prompts_needed]


def run_grpo(
    config: GRPOConfig,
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
        [PreTrainedTokenizerBase, PreTrainedModel, list[str], GRPOConfig, torch.device],
        list[list[dict[str, Any]]],
    ]
    | None = None,
) -> dict[str, Any]:
    """执行在线 GRPO / RLOO 训练闭环并输出不可变 JSON/JSONL 记录与校验 checkpoint。"""
    grpo.require_grpo_core()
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
        "grpo_core": sha256_file(Path(grpo.__file__)),
        "grpo_training": sha256_file(Path(__file__)),
        "sft_core": sha256_file(Path(sft.__file__)),
        "monitoring_implementation": sha256_file(Path(monitor_module.__file__)),
        "verifier_implementation": sha256_file(Path(verifier_module.__file__)),
        "backend_implementation": sha256_file(Path(hf_backend.__file__)),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    algo_slug = config.algorithm.lower().replace(".", "_").replace("-", "_")
    prefix = f"{algo_slug}-prepare-" if dry_run else f"{algo_slug}-train-"
    run_dir = Path(mkdtemp(prefix=prefix, dir=output_dir))

    preparation = {
        "mode": f"{algo_slug}_preparation",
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
        "mode": f"{algo_slug}_train",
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
        "skipped_zero_variance_steps": 0,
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
        "cost_scope": "all_online_rollouts_including_zero_variance_groups_plus_old_ref_policy_forwards",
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
    failed = False
    phase = "tracking_setup"
    artifacts: dict[str, Path] = {
        "preparation.json": run_dir / "preparation.json",
        "metrics.jsonl": run_dir / "metrics.jsonl",
        "rollout_summary.jsonl": run_dir / "rollout_summary.jsonl",
    }

    loader = model_loader if model_loader is not None else load_initial
    sampler = rollout_fn if rollout_fn is not None else _rollout_with_kv_cache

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
            # 与 SFT / RSFT / DPO 一致：保留 FP32 主权重，前向反传用 bf16 autocast。
            model.float()
            model.config.use_cache = False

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

            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=config.learning_rate,
                weight_decay=config.weight_decay,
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
                parameters=sum(p.numel() for p in model.parameters()),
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
            summary["dynamic_update_batches"] = 0
            summary["discarded_zero_variance_groups"] = 0
            buffered_groups: list[
                tuple[list[tuple[list[int], list[int]]], list[float]]
            ] = []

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

                # 2) 规则验证器打分 + 完整生成成本统计
                rewards_matrix: list[list[float]] = []
                sequences: list[tuple[list[int], list[int]]] = []
                seq_group_indices: list[int] = []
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

                for g_idx, (ex, p_ids, group_items) in enumerate(
                    zip(
                        batch_examples,
                        prompt_token_lists,
                        grouped_generations,
                        strict=True,
                    )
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
                        outcome = str(ver.outcome)
                        outcome_counts[outcome] += 1
                        comp_ids = [int(t) for t in item["completion_token_ids"]]
                        gen_len = len(comp_ids)
                        group_tokens += gen_len
                        all_lengths.append(gen_len)
                        if reward_val > 0.5:
                            correct_lengths.append(gen_len)
                        else:
                            wrong_lengths.append(gen_len)
                        group_rewards.append(reward_val)
                        sequences.append((p_ids, comp_ids))
                        seq_group_indices.append(g_idx)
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

                rewards_tensor = torch.tensor(rewards_matrix, dtype=torch.float32)
                advantages_2d, adv_stats = grpo.compute_group_advantages(
                    rewards_tensor,
                    advantage_mode=config.advantage_mode,
                    use_std_norm=config.use_std_norm,
                    update_signs=config.update_signs,
                )
                zero_var_mask = adv_stats["zero_variance_mask"]
                assert isinstance(zero_var_mask, torch.Tensor)

                step_rollout_tokens = sum(group_token_totals)
                step_zero_var_tokens = sum(
                    tok
                    for tok, is_zv in zip(
                        group_token_totals, zero_var_mask.tolist(), strict=True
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

                # 按需过滤零方差组（E4 消融）或执行等生成预算 DAPO 动态采样缓冲凑批。
                is_final = rollout_step == planned_rollout_steps
                flat_advantages = advantages_2d.reshape(-1)
                update_batches: list[
                    tuple[list[tuple[list[int], list[int]]], list[float]]
                ] = []

                if config.dynamic_sampling:
                    summary["discarded_zero_variance_groups"] += int(
                        zero_var_mask.sum().item()
                    )
                    for g_idx, is_zv in enumerate(zero_var_mask.tolist()):
                        if not is_zv:
                            g_seqs = [
                                sequences[i]
                                for i, grp in enumerate(seq_group_indices)
                                if grp == g_idx
                            ]
                            g_advs = [
                                float(flat_advantages[i].item())
                                for i, grp in enumerate(seq_group_indices)
                                if grp == g_idx
                            ]
                            buffered_groups.append((g_seqs, g_advs))
                    while len(buffered_groups) >= config.prompts_per_step or (
                        is_final and len(buffered_groups) > 0
                    ):
                        chunk = buffered_groups[: config.prompts_per_step]
                        del buffered_groups[: config.prompts_per_step]
                        b_seqs = [seq for g_s, _ in chunk for seq in g_s]
                        b_advs = [adv for _, g_a in chunk for adv in g_a]
                        update_batches.append((b_seqs, b_advs))
                else:
                    if config.filter_zero_variance:
                        summary["discarded_zero_variance_groups"] += int(
                            zero_var_mask.sum().item()
                        )
                        active_indices = [
                            idx
                            for idx, g_idx in enumerate(seq_group_indices)
                            if not bool(zero_var_mask[g_idx].item())
                        ]
                    else:
                        active_indices = list(range(len(sequences)))
                    if active_indices:
                        update_batches.append(
                            (
                                [sequences[i] for i in active_indices],
                                [
                                    float(flat_advantages[i].item())
                                    for i in active_indices
                                ],
                            )
                        )

                skipped_step = len(update_batches) == 0
                old_seconds = 0.0
                ref_seconds = 0.0
                update_seconds = 0.0
                iter_losses: list[float] = []
                iter_pg_losses: list[float] = []
                iter_kls: list[float] = []
                iter_clip_fracs: list[float] = []
                iter_clip_high_fracs: list[float] = []
                iter_ratio_means: list[float] = []
                iter_ratio_maxs: list[float] = []
                iter_ratio_mins: list[float] = []
                iter_approx_kls: list[float] = []
                iter_entropies: list[float] = []
                iter_grad_norms: list[float] = []

                if skipped_step:
                    summary["skipped_zero_variance_steps"] += 1
                else:
                    for active_sequences, active_advantages in update_batches:
                        summary["dynamic_update_batches"] += 1

                        # 3) 计算采样快照 old_logprobs（micro_batch_size=1 对齐训练精度）
                        _synchronize(device)
                        old_t0 = perf_counter()
                        old_logps_list, old_in_toks = _compute_batch_logprobs_no_grad(
                            model,
                            active_sequences,
                            max_sequence_length=config.max_sequence_length,
                            temperature=config.temperature,
                            device=device,
                        )
                        _synchronize(device)
                        batch_old_sec = perf_counter() - old_t0
                        old_seconds += batch_old_sec
                        summary["old_logprobs_seconds_total"] += batch_old_sec
                        summary["input_tokens_forward"] += old_in_toks

                        # 4) 可选计算冻结参考模型 ref_logprobs（支持 CPU 卸载省显存）
                        ref_logps_list: list[torch.Tensor] | None = None
                        if ref_model is not None and config.kl_beta > 0.0:
                            _synchronize(device)
                            ref_t0 = perf_counter()
                            if (
                                config.ref_model_offload_to_cpu
                                and device.type == "cuda"
                            ):
                                torch.cuda.empty_cache()
                                ref_model.to(device)
                            try:
                                ref_logps_list, ref_in_toks = (
                                    _compute_batch_logprobs_no_grad(
                                        ref_model,
                                        active_sequences,
                                        max_sequence_length=config.max_sequence_length,
                                        temperature=config.temperature,
                                        device=device,
                                    )
                                )
                            finally:
                                if (
                                    config.ref_model_offload_to_cpu
                                    and device.type == "cuda"
                                ):
                                    ref_model.to("cpu")
                                    torch.cuda.empty_cache()
                            _synchronize(device)
                            batch_ref_sec = perf_counter() - ref_t0
                            ref_seconds += batch_ref_sec
                            summary["ref_logprobs_seconds_total"] += batch_ref_sec
                            summary["input_tokens_forward"] += ref_in_toks

                        # 5) 执行 num_iterations 轮策略梯度更新（逐条精确累积梯度）
                        num_active = len(active_sequences)
                        total_active_resp_tokens = sum(
                            min(
                                len(comp_ids),
                                config.max_sequence_length - len(p_ids),
                            )
                            for p_ids, comp_ids in active_sequences
                        )
                        model.train()
                        for iter_idx in range(config.num_iterations):
                            _synchronize(device)
                            upd_t0 = perf_counter()
                            optimizer.zero_grad(set_to_none=True)

                            loss_acc = 0.0
                            pg_acc = 0.0
                            kl_weighted_sum = 0.0
                            clip_weighted_sum = 0.0
                            clip_high_weighted_sum = 0.0
                            ratio_weighted_sum = 0.0
                            approx_kl_weighted_sum = 0.0
                            entropy_weighted_sum = 0.0
                            tok_total = 0
                            r_max = float("-inf")
                            r_min = float("inf")
                            nonfinite_loss = False

                            for seq_idx, (p_ids, comp_ids) in enumerate(
                                active_sequences
                            ):
                                input_ids, attention_mask, labels = (
                                    _build_sequence_tensors(
                                        p_ids,
                                        comp_ids,
                                        max_sequence_length=config.max_sequence_length,
                                        device=device,
                                    )
                                )
                                summary["input_tokens_forward"] += int(
                                    input_ids.numel()
                                )
                                with _autocast_context(device):
                                    logits = model(
                                        input_ids=input_ids,
                                        attention_mask=attention_mask,
                                    ).logits
                                policy_lp, valid_mask, entropy = (
                                    grpo.compute_per_token_logprobs(
                                        logits,
                                        labels,
                                        temperature=config.temperature,
                                        compute_entropy=True,
                                    )
                                )
                                del logits
                                seq_toks = int(valid_mask.sum().item())
                                summary["supervised_tokens_forward"] += seq_toks

                                old_lp = old_logps_list[seq_idx].unsqueeze(0).to(device)
                                ref_lp = (
                                    ref_logps_list[seq_idx].unsqueeze(0).to(device)
                                    if ref_logps_list is not None
                                    else None
                                )
                                adv_t = torch.tensor(
                                    [active_advantages[seq_idx]],
                                    dtype=torch.float32,
                                    device=device,
                                )
                                seq_loss, seq_metrics = grpo.compute_grpo_loss(
                                    policy_lp,
                                    old_lp,
                                    valid_mask,
                                    adv_t,
                                    ref_logprobs=ref_lp,
                                    clip_eps=config.clip_eps,
                                    clip_eps_high=config.clip_eps_high,
                                    kl_beta=config.kl_beta,
                                    length_norm=config.length_norm,
                                    constant_norm_length=config.max_new_tokens,
                                )
                                if not torch.isfinite(seq_loss).item():
                                    nonfinite_loss = True
                                    summary["nonfinite_loss_events"] += 1
                                    break

                                # 按所选长度归一化口径精确加权，使逐序列反传等价于整批求导。
                                if config.length_norm == "token_mean":
                                    weight = seq_toks / float(total_active_resp_tokens)
                                else:
                                    weight = 1.0 / float(num_active)
                                (seq_loss * weight).backward()

                                loss_acc += seq_metrics["loss"] * weight
                                pg_acc += seq_metrics["pg_loss"] * weight
                                kl_weighted_sum += seq_metrics["kl_mean"] * seq_toks
                                clip_weighted_sum += (
                                    seq_metrics["clip_fraction"] * seq_toks
                                )
                                clip_high_weighted_sum += (
                                    seq_metrics["clip_high_fraction"] * seq_toks
                                )
                                ratio_weighted_sum += (
                                    seq_metrics["ratio_mean"] * seq_toks
                                )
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
                                raise RuntimeError("Non-finite GRPO loss detected")

                            grad_norm = float(
                                torch.nn.utils.clip_grad_norm_(
                                    model.parameters(), config.max_grad_norm
                                ).item()
                            )
                            if not math.isfinite(grad_norm):
                                summary["nonfinite_gradient_events"] += 1
                                optimizer.zero_grad(set_to_none=True)
                                raise RuntimeError(
                                    "Non-finite GRPO gradient norm detected"
                                )

                            if config.dynamic_sampling:
                                # 按已消耗的在线生成预算比例同步余弦学习率，确保 29,600 条预算结束时平滑衰减到位。
                                budget_progress_step = (
                                    rollout_step - 1
                                ) * config.num_iterations + iter_idx
                                optimizer.param_groups[0]["lr"] = (
                                    config.learning_rate
                                    * _lr_multiplier(
                                        budget_progress_step,
                                        planned_optimizer_steps,
                                        warmup_steps,
                                    )
                                )
                            optimizer.step()
                            # 更新完立即释放 ~2 GiB 梯度显存，避免在下一轮 Rollout 与 ref_model 搬上 GPU 时叠加峰值。
                            optimizer.zero_grad(set_to_none=True)
                            if not config.dynamic_sampling:
                                scheduler.step()
                            optimizer_step += 1
                            summary["optimizer_steps"] = optimizer_step
                            if grad_norm > config.max_grad_norm:
                                summary["gradient_clipped_steps"] += 1

                            _synchronize(device)
                            iter_sec = perf_counter() - upd_t0
                            update_seconds += iter_sec
                            summary["policy_update_seconds_total"] += iter_sec

                            iter_losses.append(loss_acc)
                            iter_pg_losses.append(pg_acc)
                            iter_kls.append(kl_weighted_sum / max(1, tok_total))
                            iter_clip_fracs.append(
                                clip_weighted_sum / max(1, tok_total)
                            )
                            iter_clip_high_fracs.append(
                                clip_high_weighted_sum / max(1, tok_total)
                            )
                            iter_ratio_means.append(
                                ratio_weighted_sum / max(1, tok_total)
                            )
                            iter_ratio_maxs.append(r_max)
                            iter_ratio_mins.append(r_min)
                            iter_approx_kls.append(
                                approx_kl_weighted_sum / max(1, tok_total)
                            )
                            iter_entropies.append(
                                entropy_weighted_sum / max(1, tok_total)
                            )
                            iter_grad_norms.append(grad_norm)

                summary["rollout_steps_completed"] = rollout_step
                summary["completed_compute_seconds"] = (
                    summary["rollout_seconds_total"]
                    + summary["old_logprobs_seconds_total"]
                    + summary["ref_logprobs_seconds_total"]
                    + summary["policy_update_seconds_total"]
                )
                total_gens = len(sequences)
                step_metrics: dict[str, Any] = {
                    "train/rollout_step": rollout_step,
                    "train/optimizer_step": optimizer_step,
                    "train/skipped_zero_variance_step": int(skipped_step),
                    "train/reward_mean": float(adv_stats["mean_reward"]),
                    "train/group_reward_std_mean": float(adv_stats["mean_group_std"]),
                    "train/effective_group_fraction": float(
                        adv_stats["effective_group_fraction"]
                    ),
                    "train/zero_variance_group_fraction": float(
                        adv_stats["zero_variance_group_fraction"]
                    ),
                    "train/all_correct_groups": int(adv_stats["all_correct_groups"]),
                    "train/all_wrong_groups": int(adv_stats["all_wrong_groups"]),
                    "train/mixed_groups": int(adv_stats["effective_groups"]),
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
                    "train/learning_rate": float(optimizer.param_groups[0]["lr"]),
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
                if iter_losses:
                    step_metrics.update(
                        {
                            "train/loss": sum(iter_losses) / len(iter_losses),
                            "train/pg_loss": sum(iter_pg_losses) / len(iter_pg_losses),
                            "train/kl_mean": sum(iter_kls) / len(iter_kls),
                            "train/clip_fraction": sum(iter_clip_fracs)
                            / len(iter_clip_fracs),
                            "train/clip_high_fraction": sum(iter_clip_high_fracs)
                            / len(iter_clip_high_fracs),
                            "train/ratio_mean": sum(iter_ratio_means)
                            / len(iter_ratio_means),
                            "train/ratio_max": max(iter_ratio_maxs),
                            "train/ratio_min": min(iter_ratio_mins),
                            "train/approx_kl_old_new": sum(iter_approx_kls)
                            / len(iter_approx_kls),
                            "train/policy_entropy": sum(iter_entropies)
                            / len(iter_entropies),
                            "train/gradient_norm": sum(iter_grad_norms)
                            / len(iter_grad_norms),
                            "train/gradient_clipped": int(
                                any(g > config.max_grad_norm for g in iter_grad_norms)
                            ),
                        }
                    )
                step_metrics.update(system_metrics(run_dir, device))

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
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return summary
