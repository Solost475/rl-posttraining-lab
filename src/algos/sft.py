"""回答位置监督与 causal SFT 损失；与数据准备、优化器和日志分离。"""

import torch
import torch.nn.functional as F

IGNORE_INDEX = -100


def build_response_labels(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_lengths: torch.Tensor,
) -> torch.Tensor:
    """构造与 input_ids 同形状、同设备的 torch.long labels，不在此处 shift。

    输入使用右侧 padding：input_ids/attention_mask 为 [B, T]，
    prompt_lengths 为 [B]，表示每条回答开始前的 token 数。
    只保留真实回答位置的 token ID；prompt 和 padding 置为 IGNORE_INDEX。
    不能直接修改 input_ids；也不能按 token ID 屏蔽 padding（pad 可等于 EOS）。
    无回答的样本应抛出 ValueError，不能产生静默 NaN。
    """
    if input_ids.ndim != 2 or attention_mask.shape != input_ids.shape:
        raise ValueError("input_ids and attention_mask must have shape [B, T]")
    batch_size, sequence_length = input_ids.shape
    if batch_size == 0 or sequence_length < 2 or prompt_lengths.shape != (batch_size,):
        raise ValueError("Expected nonempty sequences and prompt_lengths of shape [B]")
    if input_ids.dtype != torch.long or prompt_lengths.dtype != torch.long:
        raise TypeError("input_ids and prompt_lengths must use torch.long")
    if (
        attention_mask.device != input_ids.device
        or prompt_lengths.device != input_ids.device
    ):
        raise ValueError("All label inputs must be on the same device")
    if not ((attention_mask == 0) | (attention_mask == 1)).all().item():
        raise ValueError("attention_mask must contain only zeros and ones")

    positions = torch.arange(sequence_length, device=input_ids.device)[None, :]
    lengths = attention_mask.long().sum(dim=1)
    if not torch.equal(attention_mask.bool(), positions < lengths[:, None]):
        raise ValueError("SFT expects right padding without gaps")
    if ((prompt_lengths < 0) | (prompt_lengths >= lengths)).any().item():
        raise ValueError("Each sequence must contain a response after its prompt")

    # 用位置与真实长度判定监督区间，不按 token ID 删掉与 pad 同 ID 的 EOS。
    response_mask = (positions >= prompt_lengths[:, None]) & attention_mask.bool()
    if not response_mask[:, 1:].any(dim=1).all().item():
        raise ValueError("Each sequence must have a predictable response target")
    # labels 不提前 shift：先复制再屏蔽，保证模型输入完全不被修改。
    return input_ids.clone().masked_fill_(~response_mask, IGNORE_INDEX)


def compute_sft_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """返回可反传的标量：所有有效回答 token 的平均 causal cross entropy。

    logits 为 [B, T, V]，labels 为 [B, T]。预测位置 t 对齐目标 t+1，
    忽略 -100；只 shift 一次。建议用 float32 做交叉熵归约。
    分母是有效目标 token 总数，不是 batch 大小或完整序列长度。
    无有效目标时抛出 ValueError；不要返回 detach 后的数值。
    """
    if logits.ndim != 3 or labels.shape != logits.shape[:2]:
        raise ValueError("Expected logits [B, T, V] and matching labels [B, T]")
    if not logits.is_floating_point() or labels.dtype != torch.long:
        raise TypeError("logits must be floating point and labels must use torch.long")
    if logits.device != labels.device:
        raise ValueError("logits and labels must be on the same device")
    if logits.shape[-1] < 1:
        raise ValueError("Vocabulary must be nonempty")

    # 位置 t 的输出预测 t+1；最后一项输出没有后继目标，因此只 shift 一次。
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    valid_targets = shift_labels[shift_labels != IGNORE_INDEX]
    if valid_targets.numel() == 0:
        raise ValueError("SFT loss requires at least one valid shifted target")
    if ((valid_targets < 0) | (valid_targets >= logits.shape[-1])).any().item():
        raise ValueError("Target token ID is outside the vocabulary")

    # FP32 归约保留 autograd；mean 的分母是非 -100 目标数，不是序列数。
    return F.cross_entropy(
        shift_logits.reshape(-1, logits.shape[-1]).float(),
        shift_labels.reshape(-1),
        ignore_index=IGNORE_INDEX,
        reduction="mean",
    )


def require_sft_core() -> None:
    """启动训练前用 CPU 小张量检查接口，不接触模型、GPU 或 Forge。"""
    ids = torch.tensor([[1, 2, 3, 4]])
    labels = build_response_labels(ids, torch.ones_like(ids), torch.tensor([2]))
    if labels.shape != ids.shape or labels.dtype != torch.long:
        raise ValueError("SFT labels must match input_ids shape and dtype")
    logits = torch.zeros(1, 4, 8, requires_grad=True)
    loss = compute_sft_loss(logits, labels)
    if loss.ndim != 0 or not loss.requires_grad or not torch.isfinite(loss).item():
        raise ValueError("SFT loss must be a finite differentiable scalar")
    loss.backward()
