"""SFT 手算契约与边界回归；核心实现不再使用占位 xfail。"""

import math

import pytest
import torch

from algos.sft import build_response_labels, compute_sft_loss


def test_response_labels_exclude_prompt_and_padding_without_mutation() -> None:
    ids = torch.tensor([[1, 2, 3, 4, 4], [1, 2, 4, 4, 4]])
    original = ids.clone()
    attention = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]])
    labels = build_response_labels(ids, attention, torch.tensor([3, 2]))
    # ID=4 同时代表真实结束 token 和 padding，必须按位置区分。
    torch.testing.assert_close(
        labels, torch.tensor([[-100, -100, -100, 4, 4], [-100, -100, 4, -100, -100]])
    )
    torch.testing.assert_close(ids, original)
    assert labels.dtype == torch.long


def test_response_labels_preserve_first_answer_token() -> None:
    ids = torch.tensor([[1, 2, 3]])
    labels = build_response_labels(ids, torch.ones_like(ids), torch.tensor([2]))
    torch.testing.assert_close(labels, torch.tensor([[-100, -100, 3]]))


def test_response_labels_reject_empty_response() -> None:
    ids = torch.tensor([[1, 2]])
    with pytest.raises(ValueError):
        build_response_labels(ids, torch.ones_like(ids), torch.tensor([2]))


def test_loss_uses_exactly_one_shift_and_ignores_prompt() -> None:
    logits = torch.zeros(1, 4, 3)
    logits[0, 1] = torch.log(torch.tensor([0.1, 0.2, 0.7]))
    logits[0, 2] = torch.log(torch.tensor([0.2, 0.6, 0.2]))
    logits.requires_grad_()
    loss = compute_sft_loss(logits, torch.tensor([[-100, -100, 2, 1]]))
    assert loss.item() == pytest.approx((-math.log(0.7) - math.log(0.6)) / 2, rel=1e-6)
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert torch.count_nonzero(logits.grad[0, 0]) == 0
    assert torch.count_nonzero(logits.grad[0, 1]) > 0
    assert torch.count_nonzero(logits.grad[0, 3]) == 0


def test_loss_weights_tokens_not_sequences() -> None:
    logits = torch.zeros(2, 4, 2)
    logits[0, 0] = torch.log(torch.tensor([0.2, 0.8]))
    logits[1, 0] = torch.log(torch.tensor([0.6, 0.4]))
    logits[1, 1] = torch.log(torch.tensor([0.6, 0.4]))
    logits[1, 2] = torch.log(torch.tensor([0.6, 0.4]))
    logits.requires_grad_()
    labels = torch.tensor([[-100, 1, -100, -100], [-100, 0, 0, 0]])
    assert compute_sft_loss(logits, labels).item() == pytest.approx(
        (-math.log(0.8) - 3 * math.log(0.6)) / 4, rel=1e-6
    )


def test_loss_rejects_no_valid_shifted_targets() -> None:
    with pytest.raises(ValueError):
        compute_sft_loss(
            torch.zeros(1, 3, 5, requires_grad=True), torch.full((1, 3), -100)
        )


def test_loss_does_not_modify_labels() -> None:
    labels = torch.tensor([[-100, -100, 2]])
    original = labels.clone()
    loss = compute_sft_loss(torch.zeros(1, 3, 4, requires_grad=True), labels)
    assert loss.ndim == 0 and loss.requires_grad
    torch.testing.assert_close(labels, original)


@pytest.mark.parametrize(
    "change",
    [
        "shape",
        "prompt_shape",
        "negative_prompt",
        "empty_row",
        "left_padding",
        "padding_gap",
        "nonbinary_mask",
    ],
)
def test_labels_reject_invalid_boundaries(change: str) -> None:
    ids = torch.tensor([[1, 2, 3, 4]])
    attention = torch.ones_like(ids)
    prompts = torch.tensor([2])
    if change == "shape":
        attention = attention[:, :-1]
    elif change == "prompt_shape":
        prompts = torch.tensor([[2]])
    elif change == "negative_prompt":
        prompts = torch.tensor([-1])
    elif change == "empty_row":
        attention.zero_()
    elif change == "left_padding":
        attention[0, 0] = 0
    elif change == "padding_gap":
        attention[0, 2] = 0
    else:
        attention[0, 0] = 2
    with pytest.raises(ValueError):
        build_response_labels(ids, attention, prompts)


@pytest.mark.parametrize("change", ["ids", "prompts"])
def test_labels_reject_noninteger_token_positions(change: str) -> None:
    ids = torch.tensor([[1, 2, 3]])
    prompts = torch.tensor([2])
    if change == "ids":
        ids = ids.float()
    else:
        prompts = prompts.float()
    with pytest.raises(TypeError):
        build_response_labels(ids, torch.ones_like(ids), prompts)


def test_labels_accept_boolean_attention_and_zero_length_prompt() -> None:
    ids = torch.tensor([[1, 2, 3, 0]])
    labels = build_response_labels(
        ids, torch.tensor([[True, True, True, False]]), torch.tensor([0])
    )
    torch.testing.assert_close(labels, torch.tensor([[1, 2, 3, -100]]))


def test_labels_reject_device_mismatch_without_touching_gpu() -> None:
    with pytest.raises(ValueError, match="same device"):
        build_response_labels(
            torch.tensor([[1, 2, 3]]),
            torch.ones(1, 3),
            torch.empty(1, dtype=torch.long, device="meta"),
        )


@pytest.mark.parametrize(
    "change",
    [
        "shape",
        "vocabulary",
        "all_ignored",
        "first_position_only",
        "too_large",
        "negative",
    ],
)
def test_loss_rejects_invalid_targets(change: str) -> None:
    logits = torch.zeros(1, 3, 4, requires_grad=True)
    labels = torch.tensor([[-100, -100, 2]])
    if change == "shape":
        labels = labels[:, :-1]
    elif change == "vocabulary":
        logits = torch.empty(1, 3, 0, requires_grad=True)
    elif change == "all_ignored":
        labels.fill_(-100)
    elif change == "first_position_only":
        labels = torch.tensor([[2, -100, -100]])
    elif change == "too_large":
        labels[0, 2] = 4
    else:
        labels[0, 2] = -1
    with pytest.raises(ValueError):
        compute_sft_loss(logits, labels)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_loss_uses_fp32_reduction_and_preserves_low_precision_gradients(
    dtype: torch.dtype,
) -> None:
    logits = torch.zeros(1, 3, 4, dtype=dtype, requires_grad=True)
    loss = compute_sft_loss(logits, torch.tensor([[-100, -100, 2]]))
    assert loss.dtype == torch.float32
    assert loss.item() == pytest.approx(math.log(4))
    loss.backward()
    assert logits.grad.dtype == dtype and torch.isfinite(logits.grad).all()
    assert logits.grad[0, 1, 2].item() == pytest.approx(-0.75)


def test_loss_allows_an_ignored_row_without_diluting_token_mean() -> None:
    logits = torch.zeros(2, 3, 4, requires_grad=True)
    labels = torch.tensor([[-100, -100, -100], [-100, -100, 2]])
    loss = compute_sft_loss(logits, labels)
    assert loss.item() == pytest.approx(math.log(4))
    loss.backward()
    assert torch.count_nonzero(logits.grad[0]) == 0


def test_loss_accepts_noncontiguous_tensors() -> None:
    logits = torch.zeros(3, 2, 4).transpose(0, 1).requires_grad_()
    labels = torch.tensor([[-100, -100], [-100, -100], [1, 2]]).transpose(0, 1)
    assert not logits.is_contiguous() and not labels.is_contiguous()
    loss = compute_sft_loss(logits, labels)
    assert loss.item() == pytest.approx(math.log(4))
    loss.backward()
    assert torch.isfinite(logits.grad).all()


def test_core_startup_probe_now_succeeds() -> None:
    from algos.sft import require_sft_core

    require_sft_core()
