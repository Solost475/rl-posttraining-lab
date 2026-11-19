"""SFT 的 token 统计与只读验证；不把 teacher-forced 指标当成解题准确率。"""

import math
import random
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from time import perf_counter
from typing import TYPE_CHECKING

import torch
from transformers import PreTrainedModel

from algos import sft

if TYPE_CHECKING:
    from algos.sft_data import SFTExample


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@contextmanager
def evaluation_state(model: PreTrainedModel) -> Iterator[None]:
    """验证/生成不能改变训练模式、随机流或梯度；不在这里清空已有 grad。"""
    python_state = random.getstate()
    cpu_state = torch.random.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if model.device.type == "cuda" else None
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        with torch.inference_mode():
            yield
    finally:
        for module, training in modes:
            module.training = training
        random.setstate(python_state)
        torch.random.set_rng_state(cpu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)


def sample_indices(length: int, count: int, device: torch.device) -> torch.Tensor:
    """整数等距抽样；float32 linspace 在大 embedding 上会把末端舍入到越界。"""
    if length < 1 or count < 0:
        raise ValueError("Invalid sampling length/count")
    count = min(length, count)
    return (
        torch.arange(count, dtype=torch.long, device=device)
        * (length - 1)
        // max(count - 1, 1)
    )


def token_statistics(
    logits: torch.Tensor, labels: torch.Tensor, *, entropy_tokens: int = 0
) -> dict[str, int | float]:
    """准确率覆盖所有有效目标；熵只选确定性等距位置，避免分配全词表概率矩阵。"""
    with torch.no_grad():
        targets = labels[:, 1:]
        valid = targets != sft.IGNORE_INDEX
        tokens = int(valid.sum())
        if tokens == 0:
            raise ValueError("No supervised targets for token statistics")
        predictions = logits.detach()[:, :-1].argmax(dim=-1)
        correct = int(((predictions == targets) & valid).sum())
        positions = valid.nonzero()
        count = min(tokens, entropy_tokens)
        entropy_sum = 0.0
        if count:
            selected = sample_indices(tokens, count, labels.device)
            positions = positions[selected]
            # 每块至多 16 个 token；0.5B 的大词表也不会额外铺开整段概率。
            for chunk in positions.split(16):
                logp = logits.detach()[chunk[:, 0], chunk[:, 1]].float().log_softmax(-1)
                entropy_sum += float(-(logp.exp() * logp).sum())
        return {
            "tokens": tokens,
            "correct": correct,
            "entropy_sum": entropy_sum,
            "entropy_tokens": count,
        }


def perplexity(loss: float) -> float | None:
    # 不把溢出伪装成一个被截断的 PPL 数值。
    return math.exp(loss) if loss < 709 else None


def teacher_forced_validation(
    model: PreTrainedModel,
    examples: list["SFTExample"],
    pad_token_id: int,
    *,
    entropy_tokens: int = 16,
    on_forward: Callable[[int, int], None] | None = None,
) -> dict[str, int | float | None]:
    from algos.sft_data import SFTCollator

    if not examples:
        raise ValueError("Validation examples must be nonempty")
    collate = SFTCollator(pad_token_id)
    nll_sum = correct = tokens = inputs = entropy_sum = entropy_count = 0
    synchronize(model.device)
    started = perf_counter()
    with evaluation_state(model):
        for example in examples:
            batch = {
                key: value.to(model.device) for key, value in collate([example]).items()
            }
            with torch.autocast(
                device_type=model.device.type,
                dtype=torch.bfloat16,
                enabled=model.device.type == "cuda",
            ):
                logits = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    use_cache=False,
                ).logits
                if on_forward is not None:
                    on_forward(
                        int(batch["attention_mask"].sum()),
                        int((batch["labels"][:, 1:] != sft.IGNORE_INDEX).sum()),
                    )
                loss = sft.compute_sft_loss(logits, batch["labels"])
            if not torch.isfinite(loss).item():
                raise FloatingPointError("Non-finite validation loss")
            stats = token_statistics(
                logits, batch["labels"], entropy_tokens=entropy_tokens
            )
            nll_sum += float(loss) * stats["tokens"]
            tokens += stats["tokens"]
            correct += stats["correct"]
            inputs += int(batch["attention_mask"].sum())
            entropy_sum += stats["entropy_sum"]
            entropy_count += stats["entropy_tokens"]
            del logits, loss, batch
    synchronize(model.device)
    mean = nll_sum / tokens
    return {
        "loss": mean,
        "perplexity": perplexity(mean),
        "mean_token_accuracy": correct / tokens,
        "entropy_sampled": entropy_sum / entropy_count if entropy_count else None,
        "entropy_sample_tokens": entropy_count,
        "supervised_tokens": tokens,
        "input_tokens": inputs,
        "examples": len(examples),
        "seconds": perf_counter() - started,
    }
