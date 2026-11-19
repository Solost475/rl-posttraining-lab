import copy
import json
import math
import random
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from transformers import PreTrainedModel

from algos import sft_training as training
from algos.sft import compute_sft_loss
from algos.sft_data import SFTCollator, SFTExample
from eval.gsm8k import load_evaluation_config
from monitor import sft_monitor
from monitor.sft_metrics import (
    evaluation_state,
    teacher_forced_validation,
    token_statistics,
)
from monitor.sft_monitor import SFTMonitor, SFTMonitoringConfig


def test_token_metrics_mask_shift_and_entropy_without_gradient_side_effects() -> None:
    logits = torch.zeros(1, 4, 2)
    logits[0, 1] = torch.log(torch.tensor([0.2, 0.8]))
    logits[0, 2] = torch.log(torch.tensor([0.6, 0.4]))
    logits.requires_grad_()
    stats = token_statistics(
        logits, torch.tensor([[-100, -100, 1, 0]]), entropy_tokens=2
    )
    expected = -sum(p * math.log(p) for p in (0.2, 0.8, 0.6, 0.4))
    assert stats["correct"] == 2 and stats["tokens"] == 2
    assert stats["entropy_tokens"] == 2 and stats["entropy_sum"] == pytest.approx(
        expected
    )
    assert logits.grad is None


def test_entropy_budget_does_not_change_accuracy() -> None:
    logits = torch.zeros(1, 100, 4)
    labels = torch.ones(1, 100, dtype=torch.long)
    stats = token_statistics(logits, labels, entropy_tokens=3)
    assert stats["tokens"] == 99 and stats["entropy_tokens"] == 3
    assert stats["entropy_sum"] == pytest.approx(3 * math.log(4))


def test_evaluation_restores_rng_mixed_modes_and_grads_on_error(
    cpu_model: PreTrainedModel,
) -> None:
    cpu_model.train()
    next(iter(cpu_model.children())).train(False)
    modes = [module.training for module in cpu_model.modules()]
    original = random.getstate()
    state = torch.random.get_rng_state().clone()
    parameter = next(cpu_model.parameters())
    parameter.grad = torch.ones_like(parameter)
    with pytest.raises(RuntimeError), evaluation_state(cpu_model):
        assert not cpu_model.training and not torch.is_grad_enabled()
        random.random()
        torch.rand(10)
        raise RuntimeError("diagnostic failed")
    assert random.getstate() == original
    torch.testing.assert_close(torch.random.get_rng_state(), state)
    assert [module.training for module in cpu_model.modules()] == modes
    assert torch.all(parameter.grad == 1)


def test_validation_matches_token_weighted_reference_and_restores_training(
    cpu_model: PreTrainedModel,
) -> None:
    examples = [SFTExample("a", [1, 2, 3, 4], 2), SFTExample("b", [1, 2, 4], 2)]
    model = cpu_model
    model.train()
    expected = 0.0
    with evaluation_state(model):
        for example in examples:
            batch = SFTCollator(4)([example])
            logits = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                use_cache=False,
            ).logits
            expected += float(compute_sft_loss(logits, batch["labels"])) * (
                len(example.input_ids) - 2
            )
    observed = []
    result = teacher_forced_validation(
        model, examples, 4, on_forward=lambda a, b: observed.append((a, b))
    )
    assert result["loss"] == pytest.approx(expected / 3)
    assert result["perplexity"] == pytest.approx(math.exp(expected / 3))
    assert result["supervised_tokens"] == 3 and result["input_tokens"] == 7
    assert model.training and observed == [(4, 2), (3, 1)]
    assert all(p.grad is None for p in model.parameters())


@pytest.mark.parametrize(
    "key,value",
    [
        ("validation_every_steps", -1),
        ("generation_examples", 0),
        ("validation_limit", True),
        ("evaluate_on_start", "yes"),
        ("entropy_tokens_per_batch", -1),
    ],
)
def test_monitoring_rejects_invalid_settings(key: str, value: object) -> None:
    with pytest.raises(ValueError):
        SFTMonitoringConfig(**{key: value})


def generation() -> dict:
    return {
        "generated_text": r"\boxed{5}",
        "generated_tokens": 3,
        "generation_seconds": 0.01,
        "truncated": False,
    }


def test_periodic_monitor_uses_fixed_members_and_never_duplicates_final_step(
    sft_bundle: dict[str, Path],
    sft_tokenizer: Mock,
    cpu_model: PreTrainedModel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = sft_bundle["output"]
    root.mkdir()
    fake = Mock(return_value=generation())
    monkeypatch.setattr(sft_monitor, "generate_once", fake)
    monitor = SFTMonitor(
        SFTMonitoringConfig(
            validation_every_steps=2, generation_every_steps=2, generation_examples=1
        ),
        load_evaluation_config(sft_bundle["evaluation"]),
        sft_tokenizer,
        root,
        max_sequence_length=64,
        pad_id=0,
    )
    before = [p.detach().clone() for p in cpu_model.parameters()]
    monitor.run(cpu_model, 0)
    assert monitor.run(cpu_model, 1) == {}
    final = monitor.run(cpu_model, 2, final=True)
    assert monitor.run(cpu_model, 2, final=True) == {}
    assert (
        final["validation/examples"] == 2 and final["diagnostics/greedy_accuracy"] == 1
    )
    assert fake.call_count == 2 and monitor.totals["diagnostic_generated_tokens"] == 6
    records = [json.loads(line) for line in monitor.samples_path.open()]
    assert [row["id"] for row in records] == ["gsm8k-train-00005"] * 2
    assert all(row["provisional"] for row in records)
    assert cpu_model.training
    for p, original in zip(cpu_model.parameters(), before, strict=True):
        torch.testing.assert_close(p, original, rtol=0, atol=0)


def test_diagnostic_verifier_failure_keeps_returned_generation_cost(
    sft_bundle: dict[str, Path],
    sft_tokenizer: Mock,
    cpu_model: PreTrainedModel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = sft_bundle["output"]
    root.mkdir()
    monkeypatch.setattr(sft_monitor, "generate_once", Mock(return_value=generation()))
    monkeypatch.setattr(
        sft_monitor,
        "verify_response",
        Mock(side_effect=ValueError("verification failed")),
    )
    monitor = SFTMonitor(
        SFTMonitoringConfig(generation_every_steps=1),
        load_evaluation_config(sft_bundle["evaluation"]),
        sft_tokenizer,
        root,
        max_sequence_length=64,
        pad_id=0,
    )
    with pytest.raises(ValueError):
        monitor.run(cpu_model, 1)
    assert monitor.totals["diagnostic_generated_tokens"] == 3
    assert monitor.totals["monitoring_cost_incomplete"]
    with monitor.samples_path.open() as stream:
        assert len(list(stream)) == 1
    assert cpu_model.training


def test_periodic_validation_does_not_change_cpu_optimizer_trajectory(
    sft_bundle: dict[str, Path],
    sft_tokenizer: Mock,
    cpu_model: PreTrainedModel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = copy.deepcopy(cpu_model)
    second = copy.deepcopy(cpu_model)
    monkeypatch.setattr(
        training.AutoTokenizer, "from_pretrained", Mock(return_value=sft_tokenizer)
    )
    load = Mock(return_value=({}, sft_tokenizer, first))
    monkeypatch.setattr(training, "load_initial", load)
    config = training.load_sft_config(sft_bundle["config"])
    training.run_sft(config, sft_bundle["output"])
    load.return_value = ({}, sft_tokenizer, second)
    result = training.run_sft(
        replace(
            config,
            monitoring=SFTMonitoringConfig(
                validation_every_steps=1, evaluate_on_start=True
            ),
        ),
        sft_bundle["output"],
    )
    for a, b in zip(first.parameters(), second.parameters(), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert result["validation_examples_forward"] == 8
    assert result["last_validation_metrics"]["validation/examples"] == 2
    assert result["optimizer_steps"] == 3


def test_monitoring_logs_validation_at_same_optimizer_step_only_once(
    sft_bundle: dict[str, Path],
    sft_tokenizer: Mock,
    cpu_model: PreTrainedModel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        training.AutoTokenizer, "from_pretrained", Mock(return_value=sft_tokenizer)
    )
    monkeypatch.setattr(
        training, "load_initial", Mock(return_value=({}, sft_tokenizer, cpu_model))
    )
    tracker = Mock(url="test-url")
    tracker.run.id = "test-run"
    monkeypatch.setattr(training, "ForgeRun", Mock(return_value=tracker))
    config = replace(
        training.load_sft_config(sft_bundle["config"]),
        tracking_config=sft_bundle["tracking"],
        monitoring=SFTMonitoringConfig(
            validation_every_steps=1, evaluate_on_start=True
        ),
    )
    training.run_sft(config, sft_bundle["output"])
    assert [call.kwargs["step"] for call in tracker.log_metrics.call_args_list] == [
        0,
        1,
        2,
        3,
    ]
    for call in tracker.log_metrics.call_args_list[1:]:
        assert "train/loss" in call.args[0] and "validation/loss" in call.args[0]


def test_nonfinite_gradients_are_reported_without_optimizer_update(
    sft_bundle: dict[str, Path],
    sft_tokenizer: Mock,
    cpu_model: PreTrainedModel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        training.AutoTokenizer, "from_pretrained", Mock(return_value=sft_tokenizer)
    )
    monkeypatch.setattr(
        training, "load_initial", Mock(return_value=({}, sft_tokenizer, cpu_model))
    )
    monkeypatch.setattr(
        torch.nn.utils,
        "clip_grad_norm_",
        Mock(side_effect=RuntimeError("The total norm is non-finite")),
    )
    with pytest.raises(RuntimeError, match="non-finite"):
        training.run_sft(
            training.load_sft_config(sft_bundle["config"]), sft_bundle["output"]
        )
    summary = json.loads(next(sft_bundle["output"].glob("*/training.json")).read_text())
    assert summary["nonfinite_gradient_events"] == 1 and summary["optimizer_steps"] == 0


@pytest.mark.parametrize(
    "length,count", [(136136704, 128), (494032768, 128), (1, 128), (10, 0)]
)
def test_sample_indices_remain_in_bounds_for_large_embeddings(
    length: int, count: int
) -> None:
    from monitor.sft_metrics import sample_indices

    indices = sample_indices(length, count, torch.device("cpu"))
    assert indices.dtype == torch.long and len(indices) == min(length, count)
    if count:
        assert indices[0] == 0 and indices[-1] < length
        if length > 1:
            assert indices[-1] == length - 1
