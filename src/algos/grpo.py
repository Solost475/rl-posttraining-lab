"""GRPO / RLOO / Dr.GRPO 在线强化学习核心公式。

本模块只包含纯 PyTorch 数学计算（无模型加载与磁盘 IO），方便：
1. 逐行对照论文公式带读（组内优势、逐 token logprob、PPO-Clip 代理目标、Schulman k3 KL）；
2. 通过统一配置开关支持 E1（GRPO / RLOO）、E2（仅正/仅负优势）、E3（2×2 归一化消融）与 E4（零方差组过滤）；
3. 在 CPU 上与参照公式做严格数值对齐与解析梯度单元测试。
"""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn.functional as F

from algos.sft import IGNORE_INDEX, build_response_labels

AdvantageMode = Literal["group_mean", "leave_one_out"]
UpdateSigns = Literal["both", "positive_only", "negative_only"]
LengthNormMode = Literal["per_sequence", "constant", "token_mean"]

VALID_ADVANTAGE_MODES = frozenset({"group_mean", "leave_one_out"})
VALID_UPDATE_SIGNS = frozenset({"both", "positive_only", "negative_only"})
VALID_LENGTH_NORM_MODES = frozenset({"per_sequence", "constant", "token_mean"})

# 防止 exp(log_ratio) 或 exp(ref - policy) 在极端数值下溢出为 Inf/NaN。
LOG_RATIO_CLAMP = 20.0


def compute_group_advantages(
    rewards: torch.Tensor,
    *,
    advantage_mode: AdvantageMode = "group_mean",
    use_std_norm: bool = True,
    update_signs: UpdateSigns = "both",
    eps: float = 1e-8,
    std_unbiased: bool = False,
) -> tuple[torch.Tensor, dict[str, torch.Tensor | float | int]]:
    """计算组内相对优势 A_i 及组方差诊断统计。

    参数：
      rewards: 形状 ``[B, G]`` 的标量奖励张量（每道题采样 ``G`` 条回答的验证器得分）。
      advantage_mode:
        - ``"group_mean"``（GRPO）：基线为整组均值 ``mean(r_1..r_G)``。
        - ``"leave_one_out"``（RLOO）：第 i 条回答基线为其余 ``G-1`` 条均值
          ``A_i = r_i - (sum(r) - r_i) / (G - 1)``（无偏梯度基线，等价于 ``G/(G-1) * (r_i - mean)``）。
      use_std_norm:
        - ``True``（标准 GRPO）：除以组内标准差 ``std + eps``；当某组方差严格为 0（全对或全错）时，
          显式置优势为 ``0.0``，彻底避免除零和浮点残余噪声。
        - ``False``（Dr.GRPO / RLOO）：不做标准差缩放，消除难题/简单题之间的梯度隐式重加权。
      update_signs:
        - ``"both"``：保留正负双向更新；
        - ``"positive_only"``：仅保留正优势（``clamp(min=0)``，对照仅强化正确样本）；
        - ``"negative_only"``：仅保留负优势（``clamp(max=0)``，对照仅排斥错误样本）。
    """
    if rewards.ndim != 2:
        raise ValueError(
            "rewards must be a 2D tensor with shape [num_prompts, group_size]"
        )
    num_prompts, group_size = rewards.shape
    if num_prompts < 1 or group_size < 2:
        raise ValueError("Need at least 1 prompt and group_size >= 2")
    if advantage_mode not in VALID_ADVANTAGE_MODES:
        raise ValueError(f"Unsupported advantage_mode: {advantage_mode!r}")
    if update_signs not in VALID_UPDATE_SIGNS:
        raise ValueError(f"Unsupported update_signs: {update_signs!r}")
    if type(use_std_norm) is not bool or type(std_unbiased) is not bool:
        raise TypeError("use_std_norm and std_unbiased must be literal booleans")
    if not isinstance(eps, (int, float)) or not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be a finite positive number")

    rewards_f = rewards.float()
    if not torch.isfinite(rewards_f).all().item():
        raise ValueError("rewards must contain only finite values")

    group_mean = rewards_f.mean(dim=-1, keepdim=True)
    # 判断组内是否全相等（全对或全错等零方差组）。
    group_std = rewards_f.std(dim=-1, unbiased=std_unbiased, keepdim=True)
    zero_var_mask = (rewards_f.max(dim=-1).values - rewards_f.min(dim=-1).values) == 0

    if advantage_mode == "group_mean":
        centered = rewards_f - group_mean
    else:
        # RLOO 留一法基线：不把样本自身包含进基线，保证策略梯度估计严格无偏。
        group_sum = rewards_f.sum(dim=-1, keepdim=True)
        loo_baseline = (group_sum - rewards_f) / float(group_size - 1)
        centered = rewards_f - loo_baseline

    if use_std_norm:
        advantages = centered / (group_std + float(eps))
    else:
        advantages = centered

    # 零方差组显式归零，保证全对/全错组绝不引入数值噪声。
    advantages = torch.where(
        zero_var_mask.unsqueeze(-1), torch.zeros_like(advantages), advantages
    )

    if update_signs == "positive_only":
        advantages = torch.clamp(advantages, min=0.0)
    elif update_signs == "negative_only":
        advantages = torch.clamp(advantages, max=0.0)

    # 兼容二值 {0, 1} 奖励的分组计数（全错 <=0、全对 >=1、混合组）。
    all_wrong = (rewards_f.max(dim=-1).values <= 0.0) & zero_var_mask
    all_correct = (rewards_f.min(dim=-1).values >= 1.0) & zero_var_mask
    mixed = ~zero_var_mask

    stats: dict[str, torch.Tensor | float | int] = {
        "zero_variance_mask": zero_var_mask,
        "zero_variance_groups": int(zero_var_mask.sum().item()),
        "effective_groups": int(mixed.sum().item()),
        "all_correct_groups": int(all_correct.sum().item()),
        "all_wrong_groups": int(all_wrong.sum().item()),
        "zero_variance_group_fraction": float(zero_var_mask.float().mean().item()),
        "effective_group_fraction": float(mixed.float().mean().item()),
        "mean_group_std": float(group_std.mean().item()),
        "mean_reward": float(rewards_f.mean().item()),
    }
    return advantages, stats


def compute_per_token_logprobs(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    temperature: float = 1.0,
    compute_entropy: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """计算每个有效回答 token 位置的对数概率 log π(o_t | q, o_<t)。

    关键工程细节：
    1. 与采样分布一致：在线采样时使用 ``softmax(logits / T)``（且 ``top_k=0, top_p=1.0``），
       因此训练计算 ``old_logprobs / ref_logprobs / policy_logprobs`` 也应除以同一温度 ``T``。
    2. 省显存计算：用融合算子 ``-F.cross_entropy(..., ignore_index=-100, reduction='none')``，
       避免构造整张 ``[B, T, V]`` 的 ``log_softmax`` 张量副本。
    3. 有效掩码 ``valid_mask = (labels[:, 1:] != -100)``，严格保留回答末尾真实 EOS token。
    """
    if logits.ndim != 3 or labels.shape != logits.shape[:2]:
        raise ValueError("Expected logits [B, T, V] and matching labels [B, T]")
    if not logits.is_floating_point() or labels.dtype != torch.long:
        raise TypeError("logits must be floating point and labels must use torch.long")
    if logits.device != labels.device:
        raise ValueError("logits and labels must be on the same device")
    if logits.shape[0] < 1 or logits.shape[1] < 2 or logits.shape[2] < 1:
        raise ValueError(
            "Expected nonempty batch, sequence length >= 2, and vocab >= 1"
        )
    if (
        type(temperature) is bool
        or not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or temperature <= 0
    ):
        raise ValueError("temperature must be a finite positive number")

    batch_size, seq_len, vocab_size = logits.shape
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    valid_mask = shift_labels != IGNORE_INDEX
    if (valid_mask.sum(dim=1) == 0).any().item():
        raise ValueError("Every sequence in GRPO must have at least one valid target")

    valid_targets = shift_labels[valid_mask]
    if ((valid_targets < 0) | (valid_targets >= vocab_size)).any().item():
        raise ValueError("Target token ID is outside the vocabulary")

    scaled_logits = shift_logits.float() / float(temperature)
    per_token_nll = F.cross_entropy(
        scaled_logits.reshape(-1, vocab_size),
        shift_labels.reshape(-1),
        ignore_index=IGNORE_INDEX,
        reduction="none",
    ).view(batch_size, seq_len - 1)
    per_token_logprobs = -per_token_nll

    per_token_entropy: torch.Tensor | None = None
    if compute_entropy:
        # 仅在有效回答 token 上计算精确 Shannon 熵（nats），跳过 prompt 与 padding 节省显存。
        with torch.no_grad():
            valid_logits = scaled_logits[valid_mask]
            log_probs_valid = F.log_softmax(valid_logits, dim=-1)
            probs_valid = torch.exp(log_probs_valid)
            entropy_valid = -(probs_valid * log_probs_valid).sum(dim=-1)
            per_token_entropy = torch.zeros(
                (batch_size, seq_len - 1), dtype=torch.float32, device=logits.device
            )
            per_token_entropy[valid_mask] = entropy_valid

    return per_token_logprobs, valid_mask, per_token_entropy


def compute_kl_k3(
    policy_logprobs: torch.Tensor,
    ref_logprobs: torch.Tensor,
) -> torch.Tensor:
    """Schulman k3 逐 token KL 估计量：exp(logπ_ref - logπ_θ) - (logπ_ref - logπ_θ) - 1。

    数学性质：对任意实数 δ = logπ_ref - logπ_θ，均有 exp(δ) - δ - 1 >= 0，
    因此逐 token 恒非负、低方差且在期望上无偏等于 KL(π_θ || π_ref)。
    """
    if policy_logprobs.shape != ref_logprobs.shape:
        raise ValueError("policy_logprobs and ref_logprobs must have matching shapes")
    log_diff = torch.clamp(
        ref_logprobs.float() - policy_logprobs.float(),
        min=-LOG_RATIO_CLAMP,
        max=LOG_RATIO_CLAMP,
    )
    return torch.exp(log_diff) - log_diff - 1.0


def compute_grpo_loss(
    policy_logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    response_mask: torch.Tensor,
    advantages: torch.Tensor,
    *,
    ref_logprobs: torch.Tensor | None = None,
    clip_eps: float = 0.2,
    clip_eps_high: float | None = None,
    kl_beta: float = 0.04,
    length_norm: LengthNormMode = "per_sequence",
    constant_norm_length: int | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """计算 GRPO / RLOO / Dr.GRPO / DAPO 代理目标损失（支持 Clip-Higher 非对称裁剪与可选 k3 KL）。

    核心公式：
      ρ_{i,t} = exp(log π_θ(o_{i,t}) - log π_old(o_{i,t}))
      L_pg(i,t) = -min( ρ_{i,t} · A_i,  clip(ρ_{i,t}, 1-ε_low, 1+ε_high) · A_i )
      L_tot(i,t) = L_pg(i,t) + β · KL_k3(π_θ || π_ref)

    长度归一化口径（对应假设 H5 / E3 消融 / DAPO）：
      - ``"per_sequence"``（标准 GRPO）：每条序列先除以自身长度 ``|o_i|``，再跨序列求均值；
        缺点是正优势偏好短回答、负优势稀释长错回答的惩罚。
      - ``"constant"``（Dr.GRPO）：每条序列除以固定常数 ``constant_norm_length``（如 ``max_new_tokens``），
        再跨序列求均值，消除长度偏差。
      - ``"token_mean"``（DAPO 口径）：把 batch 内所有有效 token 摊平后统一求均值。
    """
    if policy_logprobs.ndim != 2:
        raise ValueError("policy_logprobs must have shape [N, T]")
    if old_logprobs.shape != policy_logprobs.shape:
        raise ValueError("old_logprobs must match policy_logprobs shape")
    if response_mask.shape != policy_logprobs.shape:
        raise ValueError("response_mask must match policy_logprobs shape")
    if advantages.ndim != 1 or advantages.shape[0] != policy_logprobs.shape[0]:
        raise ValueError("advantages must have shape [N]")
    if (
        type(clip_eps) is bool
        or not isinstance(clip_eps, (int, float))
        or not math.isfinite(clip_eps)
        or clip_eps <= 0
    ):
        raise ValueError("clip_eps must be a finite positive number")
    if clip_eps_high is not None and (
        type(clip_eps_high) is bool
        or not isinstance(clip_eps_high, (int, float))
        or not math.isfinite(clip_eps_high)
        or clip_eps_high <= 0
    ):
        raise ValueError("clip_eps_high must be a finite positive number or None")
    upper_clip_eps = float(clip_eps) if clip_eps_high is None else float(clip_eps_high)
    if (
        type(kl_beta) is bool
        or not isinstance(kl_beta, (int, float))
        or not math.isfinite(kl_beta)
        or kl_beta < 0
    ):
        raise ValueError("kl_beta must be a finite nonnegative number")
    if length_norm not in VALID_LENGTH_NORM_MODES:
        raise ValueError(f"Unsupported length_norm: {length_norm!r}")
    if length_norm == "constant" and (
        type(constant_norm_length) is not int or constant_norm_length < 1
    ):
        raise ValueError(
            "constant_norm_length must be a positive integer when length_norm='constant'"
        )
    if kl_beta > 0 and ref_logprobs is None:
        raise ValueError("ref_logprobs is required when kl_beta > 0")
    if ref_logprobs is not None and ref_logprobs.shape != policy_logprobs.shape:
        raise ValueError("ref_logprobs must match policy_logprobs shape")

    mask_f = response_mask.float()
    seq_lengths = mask_f.sum(dim=1)
    if (seq_lengths <= 0).any().item():
        raise ValueError("Every sequence must contain at least one response token")
    total_tokens = seq_lengths.sum()

    # old_logprobs 与 advantages 均视为停止梯度（detach）的采样快照。
    log_ratio = policy_logprobs.float() - old_logprobs.detach().float()
    clamped_log_ratio = torch.clamp(
        log_ratio, min=-LOG_RATIO_CLAMP, max=LOG_RATIO_CLAMP
    )
    ratio = torch.exp(clamped_log_ratio)
    clipped_ratio = torch.clamp(ratio, 1.0 - float(clip_eps), 1.0 + upper_clip_eps)

    adv = advantages.detach().float().unsqueeze(1)
    surr1 = ratio * adv
    surr2 = clipped_ratio * adv
    pg_loss_per_token = -torch.minimum(surr1, surr2)

    if ref_logprobs is not None and kl_beta > 0.0:
        kl_per_token = compute_kl_k3(policy_logprobs, ref_logprobs.detach())
    else:
        kl_per_token = torch.zeros_like(pg_loss_per_token)

    total_per_token = pg_loss_per_token + float(kl_beta) * kl_per_token

    def _aggregate(per_token: torch.Tensor) -> torch.Tensor:
        masked = per_token * mask_f
        if length_norm == "per_sequence":
            return (masked.sum(dim=1) / seq_lengths).mean()
        if length_norm == "constant":
            assert constant_norm_length is not None
            return (masked.sum(dim=1) / float(constant_norm_length)).mean()
        return masked.sum() / total_tokens

    loss = _aggregate(total_per_token)
    pg_loss = _aggregate(pg_loss_per_token)
    kl_mean = (kl_per_token * mask_f).sum() / total_tokens

    with torch.no_grad():
        # 严格判定“确实被 clip 且触发了悲观下界（surr2 < surr1）”的 token 比例（支持非对称 Clip-Higher）。
        clipped_low = (ratio < 1.0 - float(clip_eps)) & (adv < 0.0)
        clipped_high = (ratio > 1.0 + upper_clip_eps) & (adv > 0.0)
        is_clipped = clipped_low | clipped_high
        clip_fraction = (is_clipped.float() * mask_f).sum() / total_tokens
        clip_low_fraction = (clipped_low.float() * mask_f).sum() / total_tokens
        clip_high_fraction = (clipped_high.float() * mask_f).sum() / total_tokens
        valid_ratios = ratio[response_mask.bool()]
        approx_kl_old_new = (
            (torch.exp(-clamped_log_ratio) + clamped_log_ratio - 1.0) * mask_f
        ).sum() / total_tokens

    metrics = {
        "loss": float(loss.detach().item()),
        "pg_loss": float(pg_loss.detach().item()),
        "kl_mean": float(kl_mean.detach().item()),
        "clip_fraction": float(clip_fraction.item()),
        "clip_low_fraction": float(clip_low_fraction.item()),
        "clip_high_fraction": float(clip_high_fraction.item()),
        "ratio_mean": float(valid_ratios.mean().item()),
        "ratio_max": float(valid_ratios.max().item()),
        "ratio_min": float(valid_ratios.min().item()),
        "approx_kl_old_new": float(approx_kl_old_new.item()),
    }
    return loss, metrics


def require_grpo_core() -> None:
    """启动在线 RL 训练前用 CPU 小张量预检 GRPO 核心公式与反向梯度。"""
    rewards = torch.tensor([[1.0, 0.0, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0]])
    adv, stats = compute_group_advantages(
        rewards, advantage_mode="group_mean", use_std_norm=True
    )
    if stats["zero_variance_groups"] != 1 or not torch.allclose(adv[1], torch.zeros(4)):
        raise ValueError("GRPO zero-variance group advantage check failed")

    ids = torch.tensor([[1, 2, 3, 4], [1, 2, 5, 6]])
    mask = torch.ones_like(ids)
    labels = build_response_labels(ids, mask, torch.tensor([2, 2]))
    logits = torch.zeros(2, 4, 8, requires_grad=True)
    logps, valid_mask, entropy = compute_per_token_logprobs(
        logits, labels, temperature=1.0, compute_entropy=True
    )
    if entropy is None or int(valid_mask.sum().item()) != 4:
        raise ValueError("GRPO per-token logprob/entropy check failed")

    loss, metrics = compute_grpo_loss(
        logps,
        logps.detach(),
        valid_mask,
        torch.tensor([1.0, -1.0]),
        ref_logprobs=logps.detach(),
        clip_eps=0.2,
        kl_beta=0.04,
        length_norm="per_sequence",
    )
    if loss.ndim != 0 or not loss.requires_grad or not torch.isfinite(loss).item():
        raise ValueError("GRPO loss must be a finite differentiable scalar")
    if abs(metrics["kl_mean"]) > 1e-6 or abs(metrics["clip_fraction"]) > 1e-6:
        raise ValueError(
            "Initial GRPO step with policy==old==ref must have 0 KL and 0 clip"
        )
    loss.backward()
