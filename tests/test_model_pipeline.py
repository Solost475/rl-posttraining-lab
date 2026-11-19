import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from transformers import BatchEncoding, PreTrainedModel, Qwen2Config

from rollout import hf_backend
from tests import conftest as configuration
from tests.integration import test_gpu_model as pipeline


@pytest.fixture
def training_pair(monkeypatch: pytest.MonkeyPatch) -> tuple[Mock, PreTrainedModel]:
    config = Qwen2Config(
        vocab_size=16,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=64,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    model = hf_backend.AutoModelForCausalLM.from_config(
        config, attn_implementation="sdpa"
    )
    model.eval()
    tokenizer = Mock()
    tokenizer.apply_chat_template.return_value = BatchEncoding(
        {
            "input_ids": torch.tensor([[1, 2, 3, 4]]),
            "attention_mask": torch.ones((1, 4), dtype=torch.long),
        }
    )
    tokenizer.decode.return_value = "tiny-model test fixture"
    monkeypatch.setattr(torch.cuda, "synchronize", Mock())
    return tokenizer, model


def test_real_cpu_qwen_backward_after_generation_preserves_weights(
    training_pair: tuple[Mock, PreTrainedModel],
) -> None:
    tokenizer, model = training_pair
    original = {
        name: parameter.detach().clone() for name, parameter in model.named_parameters()
    }
    hf_backend.generate_once(tokenizer, model, pipeline.SMOKE_PROMPT, max_new_tokens=2)

    result = pipeline.check_backward(tokenizer, model)

    assert torch.isfinite(torch.tensor(result["loss"]))
    assert result["gradient_tensors"] > 0
    assert result["nonzero_gradient_tensors"] > 0
    assert result["gradients_finite"] is True
    assert result["optimizer_steps"] == 0
    assert result["backward_input_tokens"] == 4
    assert result["loss_scope"] == "all_tokens_framework_smoke_only"
    assert result["forward_backward_seconds"] > 0
    for name, parameter in model.named_parameters():
        torch.testing.assert_close(parameter, original[name], rtol=0, atol=0)
    tokenizer.apply_chat_template.assert_called_with(
        [
            {"role": "user", "content": pipeline.SMOKE_PROMPT},
            {"role": "assistant", "content": r"\boxed{5}"},
        ],
        tokenize=True,
        add_generation_prompt=False,
        return_dict=True,
        return_tensors="pt",
    )


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf")])
def test_backward_rejects_nonfinite_loss(
    bad_value: float, training_pair: tuple[Mock, PreTrainedModel]
) -> None:
    tokenizer, model = training_pair
    model.forward = Mock(
        return_value=SimpleNamespace(loss=torch.tensor(bad_value, requires_grad=True))
    )

    with pytest.raises(FloatingPointError, match="Non-finite loss"):
        pipeline.check_backward(tokenizer, model)


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf")])
def test_backward_rejects_nonfinite_gradient(
    bad_value: float, training_pair: tuple[Mock, PreTrainedModel]
) -> None:
    tokenizer, model = training_pair
    next(model.parameters()).register_hook(
        lambda gradient: torch.full_like(gradient, bad_value)
    )

    with pytest.raises(FloatingPointError, match="Non-finite gradient"):
        pipeline.check_backward(tokenizer, model)


def test_backward_rejects_missing_gradient(
    training_pair: tuple[Mock, PreTrainedModel],
) -> None:
    tokenizer, model = training_pair
    model.register_parameter("unused", torch.nn.Parameter(torch.ones(1)))

    with pytest.raises(RuntimeError, match="Missing gradient for unused"):
        pipeline.check_backward(tokenizer, model)


def test_backward_rejects_all_zero_gradients(
    training_pair: tuple[Mock, PreTrainedModel],
) -> None:
    tokenizer, model = training_pair
    for parameter in model.parameters():
        parameter.register_hook(torch.zeros_like)

    with pytest.raises(RuntimeError, match="All gradients are zero"):
        pipeline.check_backward(tokenizer, model)


def test_pipeline_uses_shared_generation_and_backward(
    tmp_path: Path,
    manifest_path: Path,
    loaders: tuple[Mock, Mock],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output_dir = tmp_path / "reports"
    backward = Mock(
        return_value={
            "loss": 1.25,
            "gradients_finite": True,
            "gradient_tensors": 1,
            "nonzero_gradient_tensors": 1,
            "optimizer_steps": 0,
        }
    )
    monkeypatch.setattr(pipeline, "check_backward", backward)

    report = pipeline.run_pipeline(manifest_path, output_dir, max_new_tokens=512)

    report_path = next(output_dir.glob("smoke-*.json"))
    assert json.loads(report_path.read_text(encoding="utf-8")) == report
    assert pipeline.generate_once is hf_backend.generate_once
    assert pipeline.load_initial is hf_backend.load_initial
    assert report["status"] == "passed"
    assert report["max_new_tokens"] == 512
    assert report["generated_tokens"] == 3
    assert report["loss"] == 1.25
    assert report["gradients_finite"] is True
    assert report["optimizer_steps"] == 0
    assert loaders[1].return_value.generate.call_count == 1
    backward.assert_called_once_with(loaders[0].return_value, loaders[1].return_value)
    loaders[1].return_value.save_pretrained.assert_not_called()


def test_failed_backward_preserves_completed_generation_cost(
    tmp_path: Path,
    manifest_path: Path,
    loaders: tuple[Mock, Mock],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output_dir = tmp_path / "reports"
    monkeypatch.setattr(
        pipeline,
        "check_backward",
        Mock(side_effect=FloatingPointError("Non-finite loss")),
    )

    with pytest.raises(FloatingPointError, match="Non-finite loss"):
        pipeline.run_pipeline(manifest_path, output_dir, max_new_tokens=512)

    report_path = next(output_dir.glob("smoke-*.json"))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["status"] == "failed"
    assert report["failed_stage"] == "backward"
    assert report["error_type"] == "FloatingPointError"
    assert report["generated_tokens"] == 3
    assert report["generation_seconds"] > 0
    assert "loss" not in report
    assert "peak_memory_allocated_bytes" not in report
    loaders[1].return_value.save_pretrained.assert_not_called()


@pytest.mark.parametrize("enabled", [False, True])
def test_gpu_selection_requires_explicit_opt_in(enabled: bool) -> None:
    config = Mock()
    config.getoption.return_value = enabled
    gpu_item = Mock()
    gpu_item.get_closest_marker.return_value = object()
    cpu_item = Mock()
    cpu_item.get_closest_marker.return_value = None

    configuration.pytest_collection_modifyitems(config, [gpu_item, cpu_item])

    config.getoption.assert_called_once_with("--run-gpu")
    cpu_item.add_marker.assert_not_called()
    if enabled:
        gpu_item.add_marker.assert_not_called()
    else:
        gpu_item.add_marker.assert_called_once()
