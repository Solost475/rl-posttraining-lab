"""DPO（直接偏好优化）核心公式：序列回答对数概率求和与 Bradley-Terry 偏好损失。"""

import math

import torch
import torch.nn.functional as F

from algos.sft import IGNORE_INDEX, build_response_labels


def compute_sequence_logprobs(
    logits: torch.Tensor, labels: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """计算每条样本在有效回答区间上的总对数概率 log π(y|x) 与有效目标 token 数。

    logits 为 [B, T, V]，labels 为 [B, T]（由 build_response_labels 构造，prompt 与
    右侧 padding 均为 -100，真实回答末尾 EOS 保留）。

    数学与工程要点：
    1. 因果语言模型位置 t 预测位置 t+1，因此只 shift 一次。
    2. 序列联合概率是各步条件概率的乘积，取对数即为求和：
       log π(y|x) = Σ_{t ∈ response} log π(y_t | x, y_<t)。
       标准 DPO（含 TRL 默认实现）使用“求和”而非“按长度求平均”。
    3. 每个有效位置上的 log π(y_t) 严格等于 -cross_entropy(logits_t, y_t)。
       调用 F.cross_entropy(..., ignore_index=-100, reduction="none") 在 FP32 中计算，
       既满足数值稳定（内置 log-sum-exp），又避免额外构造整个 [B, T, V] 的 log_softmax 张量。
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

    batch_size, seq_len, vocab_size = logits.shape
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    valid_mask = shift_labels != IGNORE_INDEX
    token_counts = valid_mask.sum(dim=1)
    if (token_counts == 0).any().item():
        raise ValueError("Every sequence in DPO must have at least one valid target")

    valid_targets = shift_labels[valid_mask]
    if ((valid_targets < 0) | (valid_targets >= vocab_size)).any().item():
        raise ValueError("Target token ID is outside the vocabulary")

    # -CE(z_t, y_t) == log_softmax(z_t)[y_t]；ignore_index=-100 位置输出精确 0.0。
    per_token_nll = F.cross_entropy(
        shift_logits.reshape(-1, vocab_size).float(),
        shift_labels.reshape(-1),
        ignore_index=IGNORE_INDEX,
        reduction="none",
    ).view(batch_size, seq_len - 1)
    sequence_logprobs = (-per_token_nll).sum(dim=1)
    return sequence_logprobs, token_counts


def compute_dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    *,
    beta: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """计算标准 DPO 损失及隐式奖励诊断指标。

    公式：
      Δ_θ = [log π_θ(y_w|x) - log π_ref(y_w|x)] - [log π_θ(y_l|x) - log π_ref(y_l|x)]
      L_DPO = -E[ log σ( β · Δ_θ ) ]

    梯度直觉（面试高频考点）：
      ∂L / ∂log π_θ(y_w) = -β · σ(-β · Δ_θ)   （拉高正确回答的概率）
      ∂L / ∂log π_θ(y_l) = +β · σ(-β · Δ_θ)   （压低错误回答的概率）
    当模型对某题已经把 chosen 排在 rejected 之上很远（β·Δ_θ 很大）时，权重 σ(-β·Δ_θ) → 0；
    当模型搞反了偏好（β·Δ_θ < 0）时，权重接近 1，自动加大纠错梯度。
    """
    if (
        type(beta) is bool
        or not isinstance(beta, (int, float))
        or not math.isfinite(beta)
        or beta <= 0
    ):
        raise ValueError("beta must be a finite positive number")

    tensors = (
        policy_chosen_logps,
        policy_rejected_logps,
        ref_chosen_logps,
        ref_rejected_logps,
    )
    if any(t.ndim != 1 or t.shape != policy_chosen_logps.shape for t in tensors):
        raise ValueError("All DPO logprob inputs must be 1D tensors of matching shape")
    if policy_chosen_logps.numel() == 0:
        raise ValueError("DPO batch cannot be empty")
    if any(not t.is_floating_point() for t in tensors):
        raise TypeError("All DPO logprob inputs must be floating point tensors")
    if any(t.device != policy_chosen_logps.device for t in tensors):
        raise ValueError("All DPO logprob inputs must be on the same device")

    # 统一在 FP32 中计算 logratio 与 logsigmoid，保证极端边距下的数值稳定。
    chosen_logratios = policy_chosen_logps.float() - ref_chosen_logps.float()
    rejected_logratios = policy_rejected_logps.float() - ref_rejected_logps.float()
    preference_logits = float(beta) * (chosen_logratios - rejected_logratios)
    losses = -F.logsigmoid(preference_logits)
    loss = losses.mean()

    # 隐式奖励 r_θ(x, y) = β · log(π_θ(y|x) / π_ref(y|x))（去掉不依赖 y 的配分函数常数）。
    chosen_rewards = (float(beta) * chosen_logratios).detach()
    rejected_rewards = (float(beta) * rejected_logratios).detach()
    reward_margins = chosen_rewards - rejected_rewards
    reward_accuracies = (chosen_rewards > rejected_rewards).float()

    metrics = {
        "chosen_rewards": chosen_rewards,
        "rejected_rewards": rejected_rewards,
        "reward_margins": reward_margins,
        "reward_accuracies": reward_accuracies,
        "chosen_logratios": chosen_logratios.detach(),
        "rejected_logratios": rejected_logratios.detach(),
    }
    return loss, metrics


def require_dpo_core() -> None:
    """启动训练前用 CPU 小张量预检 DPO 核心接口与梯度，不接触 GPU 或 Forge。"""
    ids = torch.tensor([[1, 2, 3, 4]])
    mask = torch.ones_like(ids)
    labels = build_response_labels(ids, mask, torch.tensor([2]))
    chosen_logits = torch.zeros(1, 4, 8, requires_grad=True)
    rejected_logits = torch.zeros(1, 4, 8, requires_grad=True)
    chosen_lp, chosen_cnt = compute_sequence_logprobs(chosen_logits, labels)
    rejected_lp, rejected_cnt = compute_sequence_logprobs(rejected_logits, labels)
    if chosen_cnt.item() != 2 or rejected_cnt.item() != 2:
        raise ValueError("DPO logprob token count check failed")
    loss, _ = compute_dpo_loss(
        chosen_lp,
        rejected_lp,
        chosen_lp.detach(),
        rejected_lp.detach(),
        beta=0.1,
    )
    if loss.ndim != 0 or not loss.requires_grad or not torch.isfinite(loss).item():
        raise ValueError("DPO loss must be a finite differentiable scalar")
    if not math.isclose(loss.item(), math.log(2.0), rel_tol=1e-6):
        raise ValueError("Initial DPO loss when policy == ref must equal ln(2)")
    loss.backward()
