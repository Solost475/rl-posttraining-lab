"""PPO（Actor + 共享骨干 Value Head + 逐 token GAE）核心公式。

本模块只包含纯 PyTorch 数学与轻量 ValueHead（无磁盘 IO 或模型加载），方便：
1. 逐行对照项目计划书第 8 节 PPO + GAE 公式带读（TD 残差、GAE 反向递推、回报目标、Clipped Value Loss）；
2. 在单张 16GB GPU 上以“共享主干 + 轻量线性 Value Head”（经典 TRL AutoModelForCausalLMWithValueHead 架构）
   避免同时常驻两份 0.5B FP32 模型与两套 AdamW 状态导致 OOM；
3. 在 CPU 上做手工算例校验（GAE 精确数值、掩码白化、解释方差、Actor/Critic 梯度检验）。
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from algos.grpo import LOG_RATIO_CLAMP, compute_kl_k3, compute_per_token_logprobs
from algos.sft import build_response_labels


class ValueHead(nn.Module):
    """挂载在因果语言模型最后一层隐藏状态上的标量价值头 V_φ(s_t)。

    设计要点：
    - 仅新增 hidden_size + 1 个参数（Qwen2.5-0.5B 上仅 897 个参数），显存开销可忽略；
    - 先对末层隐状态做 L2 单位归一化（F.normalize），彻底消除 Qwen2.5 末层 RMSNorm 权重
      大幅值（L2 范数可达数百）引发的冷启动价值爆炸（如 V_0 ≈ -3.2）与梯度范数失控（>150）；
    - 投影权重零初始化 + 偏置设为 init_bias=0.5（贴近 Initial 在线通过率）：
      保证冷启动 V_φ(s_t) ≡ 0.5（初始 value_loss ≤ 0.125），且首步 ∂L_vf/∂hidden ≡ 0
      不向共享骨干注入随机噪声，同时 ∂L_vf/∂proj.weight 非零可平滑学习；
    - 统一在 FP32 中执行归一化与线性投影，防止 bf16 尾数舍入影响 [0, 1] 价值回归精度。
    """

    def __init__(self, hidden_size: int, *, init_bias: float = 0.5) -> None:
        super().__init__()
        if type(hidden_size) is not int or hidden_size < 1:
            raise ValueError("hidden_size must be a positive integer")
        if (
            type(init_bias) is bool
            or not isinstance(init_bias, (int, float))
            or not math.isfinite(init_bias)
        ):
            raise ValueError("init_bias must be a finite number")
        self.hidden_size = hidden_size
        self.proj = nn.Linear(hidden_size, 1, dtype=torch.float32)
        nn.init.zeros_(self.proj.weight)
        nn.init.constant_(self.proj.bias, float(init_bias))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        normed = F.normalize(hidden_states.float(), p=2, dim=-1, eps=1e-6)
        return self.proj(normed).squeeze(-1)


def forward_actor_critic(
    model: nn.Module,
    value_head: ValueHead,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """单次前向同时得到词表 logits [B, T, V] 与状态价值 values [B, T]。

    相比开启 output_hidden_states=True（会缓存全部 25 层隐状态浪费数 GB 显存），
    直接经由骨干 model.model(...) 取最后一层隐状态，再分别送入 lm_head 与 value_head，
    仅保留最后一层激活，显存开销与纯 GRPO 基本持平。

    索引对齐说明（PPO 最易踩的 off-by-one 坑）：
    - input_ids 位置 t 的隐藏状态汇总了前文 (p, o_{<k})，用于预测位置 t+1 的动作 token；
    - 因此 logits[:, :-1] 与 values[:, :-1] 严格一一对应状态 s_t（采取动作 o_t 之前的状态价值）。
    """
    if hasattr(model, "model") and hasattr(model, "lm_head"):
        backbone_out = model.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
        hidden = backbone_out.last_hidden_state
        logits = model.lm_head(hidden)
    else:
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )
        logits = outputs.logits
        hidden = outputs.hidden_states[-1]
    values = value_head(hidden)
    return logits, values


def build_token_rewards(
    outcome_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    *,
    old_logprobs: torch.Tensor | None = None,
    ref_logprobs: torch.Tensor | None = None,
    kl_beta_in_reward: float = 0.0,
) -> torch.Tensor:
    """构造逐 token 奖励序列 r_t（形状 [B, T]）：末端结果奖励放在最后有效回答 token。

    - 若 kl_beta_in_reward > 0（经典 InstructGPT 风格 KL-in-reward）：
      中间步 r_t = -β · (log π_old(o_t) - log π_ref(o_t))，末端再叠加 +R_i；
    - 若 kl_beta_in_reward == 0（KL 放在策略损失中，与 GRPO 单变量对齐）：
      中间步 r_t = 0，仅最后有效回答 token 处 r_{T-1} = R_i ∈ {0, 1}，
      此时 V_φ(s_t) 的物理含义就是“从当前部分解题过程出发最终答对的概率”。
    """
    if response_mask.ndim != 2:
        raise ValueError("response_mask must have shape [B, T]")
    batch_size, seq_len = response_mask.shape
    if outcome_rewards.ndim != 1 or outcome_rewards.shape[0] != batch_size:
        raise ValueError("outcome_rewards must have shape [B]")
    if (
        type(kl_beta_in_reward) is bool
        or not isinstance(kl_beta_in_reward, (int, float))
        or not math.isfinite(kl_beta_in_reward)
        or kl_beta_in_reward < 0
    ):
        raise ValueError("kl_beta_in_reward must be a finite nonnegative number")
    if kl_beta_in_reward > 0 and (old_logprobs is None or ref_logprobs is None):
        raise ValueError(
            "old_logprobs and ref_logprobs are required when kl_beta_in_reward > 0"
        )

    mask_bool = response_mask.bool()
    if (mask_bool.sum(dim=1) == 0).any().item():
        raise ValueError("Every sequence must have at least one valid response token")

    token_rewards = torch.zeros(
        (batch_size, seq_len), dtype=torch.float32, device=response_mask.device
    )
    if kl_beta_in_reward > 0.0:
        assert old_logprobs is not None and ref_logprobs is not None
        kl_pen = -float(kl_beta_in_reward) * (
            old_logprobs.detach().float() - ref_logprobs.detach().float()
        )
        token_rewards = torch.where(mask_bool, kl_pen, token_rewards)

    # 找到每条样本最后一个有效回答 token 的位置索引，不受末尾可能存在的 padding 影响。
    positions = torch.arange(seq_len, device=response_mask.device).unsqueeze(0)
    last_valid_idx = (
        torch.where(mask_bool, positions, torch.full_like(positions, -1))
        .max(dim=1)
        .values
    )
    batch_indices = torch.arange(batch_size, device=response_mask.device)
    token_rewards[batch_indices, last_valid_idx] += (
        outcome_rewards.detach().float().to(response_mask.device)
    )
    return token_rewards


def compute_gae_advantages(
    token_rewards: torch.Tensor,
    values: torch.Tensor,
    response_mask: torch.Tensor,
    *,
    gamma: float = 1.0,
    lam: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    """按有效回答区间反向递推计算逐 token GAE 优势 Â_t 与回报目标 R̂_t。

    数学公式（严格对照计划书第 8 节）：
      对有效回答位置 t = T-1, T-2, ..., 0（记末态后继价值 V(s_T) ≡ 0）：
        δ_t = r_t + γ · V_old(s_{t+1}) - V_old(s_t)
        Â_t = δ_t + γ · λ · Â_{t+1}
        R̂_t = Â_t + V_old(s_t)
    非回答位置（prompt / padding）严格置 0，不参与递推传递。
    """
    if (
        token_rewards.ndim != 2
        or values.shape != token_rewards.shape
        or response_mask.shape != token_rewards.shape
    ):
        raise ValueError(
            "token_rewards, values, and response_mask must share shape [B, T]"
        )
    for name, val in (("gamma", gamma), ("lam", lam)):
        if (
            type(val) is bool
            or not isinstance(val, (int, float))
            or not math.isfinite(val)
            or not 0.0 <= val <= 1.0
        ):
            raise ValueError(f"{name} must be in [0, 1]")

    rewards_f = token_rewards.detach().float()
    values_f = values.detach().float()
    mask_bool = response_mask.bool()
    batch_size = rewards_f.shape[0]

    advantages = torch.zeros_like(rewards_f)
    returns = torch.zeros_like(rewards_f)

    # 仅沿着每条序列的有效回答索引列表做反向递推，兼容任意左侧 prompt 与右侧 padding。
    for row in range(batch_size):
        valid_indices = torch.nonzero(mask_bool[row], as_tuple=False).squeeze(-1)
        if valid_indices.numel() == 0:
            raise ValueError("Every sequence must have at least one valid token")
        gae = 0.0
        next_value = 0.0
        for pos in reversed(valid_indices.tolist()):
            val_t = float(values_f[row, pos].item())
            rew_t = float(rewards_f[row, pos].item())
            delta = rew_t + float(gamma) * next_value - val_t
            gae = delta + float(gamma) * float(lam) * gae
            advantages[row, pos] = gae
            returns[row, pos] = gae + val_t
            next_value = val_t

    return advantages, returns


def whiten_masked_advantages(
    advantages_list: list[torch.Tensor],
    masks_list: list[torch.Tensor],
    *,
    eps: float = 1e-8,
) -> tuple[list[torch.Tensor], float, float]:
    """跨整批 rollout 的全部有效回答 token 做零均值、单位标准差白化（标准 PPO 技巧）。"""
    if len(advantages_list) != len(masks_list) or not advantages_list:
        raise ValueError("advantages_list and masks_list must be aligned and nonempty")
    valid_chunks = [
        adv.float()[mask.bool()]
        for adv, mask in zip(advantages_list, masks_list, strict=True)
    ]
    all_valid = torch.cat(valid_chunks)
    if all_valid.numel() == 0:
        raise ValueError("Cannot whiten empty advantage batch")
    mean = float(all_valid.mean().item())
    std = float(all_valid.std(unbiased=False).item())
    normalized: list[torch.Tensor] = []
    for adv, mask in zip(advantages_list, masks_list, strict=True):
        m = mask.bool()
        if std < eps:
            norm_adv = torch.zeros_like(adv, dtype=torch.float32)
        else:
            norm_adv = torch.where(
                m,
                (adv.float() - mean) / (std + float(eps)),
                torch.zeros_like(adv, dtype=torch.float32),
            )
        normalized.append(norm_adv)
    return normalized, mean, std


def compute_explained_variance(
    values_pred: torch.Tensor,
    returns_target: torch.Tensor,
) -> float:
    """计算 Critic 解释方差 EV = 1 - Var(R̂ - V) / Var(R̂)，诊断 Value Head 拟合质量。

    - EV 接近 1：Critic 准确预测了后续回报；
    - EV ≈ 0：Critic 退化为常数均值预测；
    - EV < 0：Critic 预测比猜均值还差（常见于冷启动期或 critic_lr 失调）。
    """
    if values_pred.shape != returns_target.shape or values_pred.numel() == 0:
        raise ValueError("values_pred and returns_target must be matching nonempty 1D")
    y_true = returns_target.detach().float().reshape(-1)
    y_pred = values_pred.detach().float().reshape(-1)
    var_y = float(torch.var(y_true, unbiased=False).item())
    if var_y < 1e-12:
        return 0.0
    var_diff = float(torch.var(y_true - y_pred, unbiased=False).item())
    return float(1.0 - var_diff / var_y)


def compute_ppo_loss(
    policy_logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    values: torch.Tensor,
    old_values: torch.Tensor,
    response_mask: torch.Tensor,
    advantages: torch.Tensor,
    returns: torch.Tensor,
    *,
    ref_logprobs: torch.Tensor | None = None,
    clip_eps: float = 0.2,
    value_clip_eps: float = 0.2,
    vf_coef: float = 0.5,
    kl_beta: float = 0.02,
) -> tuple[torch.Tensor, dict[str, float]]:
    """计算逐 token PPO-Clip 策略损失 + Clipped Value MSE + 可选 Schulman k3 KL。

    所有项均在有效回答 token 上做 token-mean 归约，支持 micro_batch_size=1 按 token 占比精确累积。
    """
    expected = policy_logprobs.shape
    if policy_logprobs.ndim != 2:
        raise ValueError("policy_logprobs must have shape [N, T]")
    for name, tensor in (
        ("old_logprobs", old_logprobs),
        ("values", values),
        ("old_values", old_values),
        ("response_mask", response_mask),
        ("advantages", advantages),
        ("returns", returns),
    ):
        if tensor.shape != expected:
            raise ValueError(f"{name} must match policy_logprobs shape {expected}")
    if ref_logprobs is not None and ref_logprobs.shape != expected:
        raise ValueError("ref_logprobs must match policy_logprobs shape")
    if kl_beta > 0 and ref_logprobs is None:
        raise ValueError("ref_logprobs is required when kl_beta > 0")
    for name, val in (
        ("clip_eps", clip_eps),
        ("value_clip_eps", value_clip_eps),
        ("vf_coef", vf_coef),
        ("kl_beta", kl_beta),
    ):
        if (
            type(val) is bool
            or not isinstance(val, (int, float))
            or not math.isfinite(val)
        ):
            raise ValueError(f"{name} must be finite")
    if clip_eps <= 0 or value_clip_eps < 0 or vf_coef < 0 or kl_beta < 0:
        raise ValueError("Invalid PPO hyperparameter range")

    mask_f = response_mask.float()
    total_tokens = mask_f.sum()
    if float(total_tokens.item()) <= 0:
        raise ValueError("Batch must contain at least one valid response token")

    # 1) Actor PPO-Clip 代理损失
    log_ratio = policy_logprobs.float() - old_logprobs.detach().float()
    clamped_log_ratio = torch.clamp(
        log_ratio, min=-LOG_RATIO_CLAMP, max=LOG_RATIO_CLAMP
    )
    ratio = torch.exp(clamped_log_ratio)
    clipped_ratio = torch.clamp(ratio, 1.0 - float(clip_eps), 1.0 + float(clip_eps))

    adv = advantages.detach().float()
    surr1 = ratio * adv
    surr2 = clipped_ratio * adv
    pg_per_token = -torch.minimum(surr1, surr2)
    pg_loss = (pg_per_token * mask_f).sum() / total_tokens

    # 2) Critic Clipped Value MSE 损失（避免单步价值头更新过大导致特征漂移）
    val_f = values.float()
    old_val_f = old_values.detach().float()
    ret_f = returns.detach().float()
    vf_unclipped = (val_f - ret_f) ** 2
    if value_clip_eps > 0.0:
        val_clipped = old_val_f + torch.clamp(
            val_f - old_val_f, -float(value_clip_eps), float(value_clip_eps)
        )
        vf_clipped = (val_clipped - ret_f) ** 2
        vf_per_token = 0.5 * torch.maximum(vf_unclipped, vf_clipped)
    else:
        vf_per_token = 0.5 * vf_unclipped
    value_loss = (vf_per_token * mask_f).sum() / total_tokens

    # 3) 可选 Schulman k3 逐 token KL 惩罚（与 GRPO 完全同口径）
    if ref_logprobs is not None and kl_beta > 0.0:
        kl_per_token = compute_kl_k3(policy_logprobs, ref_logprobs.detach())
    else:
        kl_per_token = torch.zeros_like(pg_per_token)
    kl_mean = (kl_per_token * mask_f).sum() / total_tokens

    loss = pg_loss + float(kl_beta) * kl_mean + float(vf_coef) * value_loss

    with torch.no_grad():
        is_clipped = ((ratio < 1.0 - float(clip_eps)) & (adv < 0.0)) | (
            (ratio > 1.0 + float(clip_eps)) & (adv > 0.0)
        )
        clip_fraction = (is_clipped.float() * mask_f).sum() / total_tokens
        if value_clip_eps > 0.0:
            val_is_clipped = (
                torch.abs(val_f - old_val_f) > float(value_clip_eps)
            ).float()
            value_clip_fraction = (val_is_clipped * mask_f).sum() / total_tokens
        else:
            value_clip_fraction = torch.tensor(0.0, device=policy_logprobs.device)
        valid_ratios = ratio[response_mask.bool()]
        approx_kl_old_new = (
            (torch.exp(-clamped_log_ratio) + clamped_log_ratio - 1.0) * mask_f
        ).sum() / total_tokens

    metrics: dict[str, float] = {
        "loss": float(loss.detach().item()),
        "pg_loss": float(pg_loss.detach().item()),
        "value_loss": float(value_loss.detach().item()),
        "kl_mean": float(kl_mean.detach().item()),
        "clip_fraction": float(clip_fraction.item()),
        "value_clip_fraction": float(value_clip_fraction.item()),
        "ratio_mean": float(valid_ratios.mean().item()),
        "ratio_max": float(valid_ratios.max().item()),
        "ratio_min": float(valid_ratios.min().item()),
        "approx_kl_old_new": float(approx_kl_old_new.item()),
    }
    return loss, metrics


def require_ppo_core() -> None:
    """启动 PPO 训练前用 CPU 小张量预检 GAE、ValueHead、PPO-Clip 与 Actor/Critic 双梯度。"""
    ids = torch.tensor([[1, 2, 3, 4], [1, 2, 5, 6]])
    mask = torch.ones_like(ids)
    labels = build_response_labels(ids, mask, torch.tensor([2, 2]))
    logits = torch.zeros(2, 4, 8, requires_grad=True)
    logps, valid_mask, entropy = compute_per_token_logprobs(
        logits, labels, temperature=1.0, compute_entropy=True
    )
    if entropy is None or int(valid_mask.sum().item()) != 4:
        raise ValueError("PPO per-token logprob/entropy check failed")

    v_head = ValueHead(hidden_size=4)
    hidden = (
        torch.arange(32, dtype=torch.float32).reshape(2, 4, 4) + 1.0
    ).requires_grad_(True)
    values = v_head(hidden)[:, :-1]
    token_rewards = build_token_rewards(torch.tensor([1.0, 0.0]), valid_mask)
    adv, ret = compute_gae_advantages(
        token_rewards, values.detach(), valid_mask, gamma=1.0, lam=1.0
    )
    loss, metrics = compute_ppo_loss(
        logps,
        logps.detach(),
        values,
        values.detach(),
        valid_mask,
        adv,
        ret,
        ref_logprobs=logps.detach(),
        clip_eps=0.2,
        value_clip_eps=0.2,
        vf_coef=0.1,
        kl_beta=0.02,
    )
    if loss.ndim != 0 or not loss.requires_grad or not torch.isfinite(loss).item():
        raise ValueError("PPO loss must be a finite differentiable scalar")
    if abs(metrics["kl_mean"]) > 1e-6 or abs(metrics["clip_fraction"]) > 1e-6:
        raise ValueError("Initial PPO step with policy==old==ref must have 0 KL/clip")
    loss.backward()
    if (
        logits.grad is None
        or v_head.proj.weight.grad is None
        or float(v_head.proj.weight.grad.abs().sum().item()) <= 0.0
    ):
        raise ValueError("PPO backward must populate both actor and critic gradients")
