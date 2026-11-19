import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from transformers import PreTrainedModel

from algos import sft
from algos import sft_training as training
from scripts import train_sft


@pytest.fixture
def engine(
    monkeypatch: pytest.MonkeyPatch, sft_tokenizer: Mock, cpu_model: PreTrainedModel
) -> dict[str, object]:
    model = cpu_model
    load = Mock(return_value=({}, sft_tokenizer, model))
    monkeypatch.setattr(training, "load_initial", load)
    tokenizer_load = Mock(return_value=sft_tokenizer)
    monkeypatch.setattr(training.AutoTokenizer, "from_pretrained", tokenizer_load)
    guard = Mock()
    monkeypatch.setattr(sft, "require_sft_core", guard)

    def toy_labels(
        ids: torch.Tensor, attention: torch.Tensor, prompts: torch.Tensor
    ) -> torch.Tensor:
        # 本 fixture 只有固定四个 token；不是通用 response-mask 实现。
        assert ids.shape[1] == 4
        return torch.tensor([[-100, -100, 3, 4]]).repeat(ids.shape[0], 1)

    # 仅验证主循环 autograd/优化器接线，不将此平方目标冒充 SFT 交叉熵。
    loss = Mock(side_effect=lambda logits, labels: logits.float().square().mean())
    monkeypatch.setattr(sft, "build_response_labels", toy_labels)
    monkeypatch.setattr(sft, "compute_sft_loss", loss)
    return {
        "load": load,
        "tokenizer_load": tokenizer_load,
        "model": model,
        "guard": guard,
        "loss": loss,
    }


def config(bundle: dict[str, Path]) -> training.SFTConfig:
    return training.load_sft_config(bundle["config"])


def test_config_resolves_paths(sft_bundle: dict[str, Path]) -> None:
    result = config(sft_bundle)
    assert result.evaluation_config == sft_bundle["evaluation"]
    assert result.training_seed == 42


@pytest.mark.parametrize(
    "field,value",
    [
        ("epochs", 0),
        ("epochs", True),
        ("micro_batch_size", -1),
        ("gradient_accumulation_steps", 0),
        ("max_sequence_length", 1),
        ("training_seed", -1),
        ("training_seed", True),
        ("training_seed", 2**32),
        ("learning_rate", 0),
        ("learning_rate", float("nan")),
        ("learning_rate", True),
        ("weight_decay", -1),
        ("max_grad_norm", 0),
        ("warmup_ratio", 1.0),
        ("checkpoint_every_steps", -1),
        ("gradient_checkpointing", "true"),
        ("upload_checkpoint_weights", 1),
    ],
)
def test_config_rejects_invalid_settings(
    field: str, value: object, sft_bundle: dict[str, Path]
) -> None:
    with pytest.raises(ValueError):
        replace(config(sft_bundle), **{field: value})


def test_dry_run_never_loads_model_calls_core_or_logs(
    sft_bundle: dict[str, Path],
    engine: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tracker = Mock()
    monkeypatch.setattr(training, "ForgeRun", tracker)
    result = training.run_sft(
        replace(config(sft_bundle), tracking_config=sft_bundle["tracking"]),
        sft_bundle["output"],
        dry_run=True,
        limit=2,
    )
    assert result["status"] == "prepared" and result["optimizer_steps"] == 0
    assert result["included_examples"] == 2 and result["provisional"] is True
    engine["load"].assert_not_called()
    engine["guard"].assert_not_called()
    tracker.assert_not_called()
    path = Path(result["run_directory"])
    assert (path / "preparation.json").is_file()
    assert not (path / "training.json").exists()


def test_missing_core_fails_before_tokenizer_gpu_or_forge(
    sft_bundle: dict[str, Path], engine: dict[str, object]
) -> None:
    engine["guard"].side_effect = NotImplementedError("pending user core")
    with pytest.raises(NotImplementedError):
        training.run_sft(config(sft_bundle), sft_bundle["output"])
    engine["load"].assert_not_called()
    engine["tokenizer_load"].assert_not_called()
    assert not sft_bundle["output"].exists()


@pytest.mark.parametrize(
    "kwargs", [{"limit": 0}, {"limit": True}, {"max_steps": -1}, {"max_steps": 0}]
)
def test_invalid_limits_fail_before_loading(
    kwargs: dict[str, int], sft_bundle: dict[str, Path], engine: dict[str, object]
) -> None:
    with pytest.raises(ValueError):
        training.run_sft(config(sft_bundle), sft_bundle["output"], **kwargs)
    engine["load"].assert_not_called()


def test_cpu_loop_updates_weights_counts_tail_and_saves_checkpoint(
    sft_bundle: dict[str, Path], engine: dict[str, object]
) -> None:
    model = engine["model"]
    original = {
        name: param.detach().clone() for name, param in model.named_parameters()
    }
    result = training.run_sft(config(sft_bundle), sft_bundle["output"])
    assert result["status"] == "completed"
    assert result["optimizer_steps"] == 3  # 5 个 microbatch，最后一个单独更新。
    assert (
        result["input_tokens_forward"] == 20
        and result["supervised_tokens_forward"] == 10
    )
    assert result["examples_forward"] == 5 and result["backward_microbatches"] == 5
    assert any(
        not torch.equal(param, original[name])
        for name, param in model.named_parameters()
    )
    directory = Path(result["run_directory"])
    assert (directory / result["final_checkpoint"] / "model.safetensors").is_file()
    checkpoint = json.loads((directory / result["checkpoints"][0]).read_text())
    assert checkpoint["optimizer_step"] == 3 and checkpoint["resume_supported"] is False
    assert all(len(value) == 64 for value in checkpoint["files_sha256"].values())
    metrics = [json.loads(line) for line in (directory / "metrics.jsonl").open()]
    assert [row["train/optimizer_step"] for row in metrics] == [1, 2, 3]
    assert metrics[-1]["cost/input_tokens"] == 20
    assert (sft_bundle["model_dir"] / "unchanged.txt").read_text() == "original"
    assert len(list(sft_bundle["model_dir"].iterdir())) == 1


def test_step_limit_and_multiple_epochs_are_real_optimizer_steps(
    sft_bundle: dict[str, Path], engine: dict[str, object]
) -> None:
    result = training.run_sft(
        replace(config(sft_bundle), epochs=3, checkpoint_every_steps=1),
        sft_bundle["output"],
        limit=2,
        max_steps=2,
    )
    assert result["optimizer_steps"] == 2 and result["examples_forward"] == 4
    assert len(result["checkpoints"]) == 2
    assert result["provisional"] is True


def test_same_run_root_creates_independent_outputs(
    sft_bundle: dict[str, Path], engine: dict[str, object]
) -> None:
    first = training.run_sft(config(sft_bundle), sft_bundle["output"], dry_run=True)
    second = training.run_sft(config(sft_bundle), sft_bundle["output"], dry_run=True)
    assert first["run_directory"] != second["run_directory"]


def test_tracking_setup_failure_precedes_gpu_and_keeps_local_failure(
    sft_bundle: dict[str, Path],
    engine: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        training, "ForgeRun", Mock(side_effect=RuntimeError("private project required"))
    )
    with pytest.raises(RuntimeError, match="private project"):
        training.run_sft(
            replace(config(sft_bundle), tracking_config=sft_bundle["tracking"]),
            sft_bundle["output"],
        )
    engine["load"].assert_not_called()
    result = json.loads(next(sft_bundle["output"].glob("*/training.json")).read_text())
    assert result["status"] == "failed" and result["failed_stage"] == "tracking_setup"
    assert result["optimizer_steps"] == 0


def test_tracker_uses_training_seed_actual_steps_and_lightweight_artifacts(
    sft_bundle: dict[str, Path],
    engine: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tracker = Mock(url="test-url")
    tracker.run.id = "test-id"
    factory = Mock(return_value=tracker)
    monkeypatch.setattr(training, "ForgeRun", factory)
    result = training.run_sft(
        replace(config(sft_bundle), tracking_config=sft_bundle["tracking"]),
        sft_bundle["output"],
        max_steps=1,
    )
    assert factory.call_args.kwargs["run_config"]["training_seed"] == 42
    assert factory.call_args.kwargs["job_type"] == "train"
    tracker.log_metrics.assert_called_once()
    assert tracker.log_metrics.call_args.kwargs["step"] == 1
    assert result["forge_run_id"] == "test-id"
    artifacts = tracker.finish_training.call_args.args[1]
    assert any(name.endswith("checkpoint.json") for name in artifacts)
    assert not any(name.endswith(".safetensors") for name in artifacts)
    receipt = json.loads((Path(result["run_directory"]) / "tracking.json").read_text())
    assert receipt["status"] == "synced"


def test_explicit_weight_upload_includes_saved_weights(
    sft_bundle: dict[str, Path],
    engine: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tracker = Mock(url="test-url")
    tracker.run.id = "test-id"
    monkeypatch.setattr(training, "ForgeRun", Mock(return_value=tracker))
    training.run_sft(
        replace(
            config(sft_bundle),
            tracking_config=sft_bundle["tracking"],
            upload_checkpoint_weights=True,
        ),
        sft_bundle["output"],
        max_steps=1,
    )
    assert any(
        name.endswith(".safetensors")
        for name in tracker.finish_training.call_args.args[1]
    )


def test_loss_failure_preserves_forward_cost_without_false_updates(
    sft_bundle: dict[str, Path], engine: dict[str, object]
) -> None:
    engine["loss"].side_effect = FloatingPointError("bad loss")
    with pytest.raises(FloatingPointError):
        training.run_sft(config(sft_bundle), sft_bundle["output"])
    result = json.loads(next(sft_bundle["output"].glob("*/training.json")).read_text())
    assert result["forward_microbatches"] == 1 and result["input_tokens_forward"] == 4
    assert result["optimizer_steps"] == 0 and result["status"] == "failed"


def test_cloud_sync_failure_does_not_delete_successful_local_run(
    sft_bundle: dict[str, Path],
    engine: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tracker = Mock(url="test-url")
    tracker.run.id = "test-id"
    tracker.finish_training.side_effect = RuntimeError("sync failed")
    monkeypatch.setattr(training, "ForgeRun", Mock(return_value=tracker))
    with pytest.raises(RuntimeError, match="sync failed"):
        training.run_sft(
            replace(config(sft_bundle), tracking_config=sft_bundle["tracking"]),
            sft_bundle["output"],
            max_steps=1,
        )
    result = json.loads(next(sft_bundle["output"].glob("*/training.json")).read_text())
    assert result["status"] == "completed" and result["optimizer_steps"] == 1
    receipt = json.loads(next(sft_bundle["output"].glob("*/tracking.json")).read_text())
    assert receipt["status"] == "failed"


def test_checkpoint_refuses_to_overwrite(
    sft_bundle: dict[str, Path], engine: dict[str, object], sft_tokenizer: Mock
) -> None:
    root = sft_bundle["output"]
    training.save_checkpoint(
        engine["model"], sft_tokenizer, root, step=1, provenance={}
    )
    with pytest.raises(FileExistsError):
        training.save_checkpoint(
            engine["model"], sft_tokenizer, root, step=1, provenance={}
        )


def test_cli_explains_pending_core(
    sft_bundle: dict[str, Path],
    engine: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    engine["guard"].side_effect = NotImplementedError("pending user core")
    monkeypatch.setattr(
        sys, "argv", ["train_sft.py", "--config", str(sft_bundle["config"])]
    )
    with pytest.raises(SystemExit) as error:
        train_sft.main()
    assert error.value.code == 2
    assert "src/algos/sft.py" in capsys.readouterr().err


def test_accumulation_weights_unequal_microbatch_tokens(
    sft_bundle: dict[str, Path],
    engine: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class ScalarModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))
            self.config = SimpleNamespace(use_cache=True)

        @property
        def device(self) -> torch.device:
            return self.weight.device

        @property
        def dtype(self) -> torch.dtype:
            return self.weight.dtype

        def forward(self, input_ids: torch.Tensor, **kwargs: object) -> SimpleNamespace:
            return SimpleNamespace(
                logits=(self.weight * input_ids.sum()).expand(1, input_ids.shape[1], 5)
            )

        def save_pretrained(self, path: Path, **kwargs: object) -> None:
            (path / "toy.txt").write_text("test only")

    model = ScalarModel()
    engine["load"].return_value = ({}, None, model)
    batches = [
        {
            "input_ids": torch.tensor([[1, 2, 3, 4]]),
            "attention_mask": torch.ones(1, 4, dtype=torch.long),
            "labels": torch.tensor([[-100, -100, 3, 4]]),
        },
        {
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.ones(1, 3, dtype=torch.long),
            "labels": torch.tensor([[-100, -100, 3]]),
        },
    ]
    monkeypatch.setattr(
        training, "SFTCollator", Mock(return_value=Mock(side_effect=batches))
    )
    engine["loss"].side_effect = lambda logits, labels: logits.mean()
    original_clip = torch.nn.utils.clip_grad_norm_
    observed = []

    def clip(parameters: object, *args: object, **kwargs: object) -> torch.Tensor:
        observed.append(model.weight.grad.item())
        return original_clip(parameters, *args, **kwargs)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", clip)
    result = training.run_sft(
        replace(config(sft_bundle), max_grad_norm=100), sft_bundle["output"], limit=2
    )
    assert observed == pytest.approx([(10 * 2 + 6) / 3])
    assert (
        result["input_tokens_forward"] == 7 and result["supervised_tokens_forward"] == 3
    )


def test_nonfinite_loss_records_cost_and_stops_without_optimizer_step(
    sft_bundle: dict[str, Path], engine: dict[str, object]
) -> None:
    engine["loss"].side_effect = lambda logits, labels: logits.sum() * float("nan")
    with pytest.raises(FloatingPointError):
        training.run_sft(config(sft_bundle), sft_bundle["output"])
    result = json.loads(next(sft_bundle["output"].glob("*/training.json")).read_text())
    assert result["optimizer_steps"] == 0
    assert result["input_tokens_forward"] == 4 and result["cost_incomplete"] is True


def test_cleanup_failure_does_not_replace_original_training_error(
    sft_bundle: dict[str, Path],
    engine: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tracker = Mock(url="test-url")
    tracker.run.id = "test-id"
    tracker.finish_training.side_effect = RuntimeError("upload failed")
    tracker.close.side_effect = RuntimeError("close failed")
    monkeypatch.setattr(training, "ForgeRun", Mock(return_value=tracker))
    engine["loss"].side_effect = FloatingPointError("original training failure")
    with (
        pytest.warns(UserWarning),
        pytest.raises(FloatingPointError, match="original training failure"),
    ):
        training.run_sft(
            replace(config(sft_bundle), tracking_config=sft_bundle["tracking"]),
            sft_bundle["output"],
        )


def test_checkpoint_failure_preserves_real_updates_and_metrics(
    sft_bundle: dict[str, Path],
    engine: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        training, "save_checkpoint", Mock(side_effect=OSError("save failed"))
    )
    with pytest.raises(OSError, match="save failed"):
        training.run_sft(config(sft_bundle), sft_bundle["output"], max_steps=1)
    result = json.loads(next(sft_bundle["output"].glob("*/training.json")).read_text())
    assert result["status"] == "failed" and result["failed_stage"] == "checkpoint_save"
    assert result["optimizer_steps"] == 1 and result["input_tokens_forward"] == 8
    assert result["cost_incomplete"] is False


def test_partial_accumulation_failure_counts_uncommitted_forwards(
    sft_bundle: dict[str, Path], engine: dict[str, object]
) -> None:
    objective = engine["loss"].side_effect

    # 第一条正常反传、第二条前向返回后失败，整个窗口尚未 optimizer.step。
    def loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if engine["loss"].call_count > 1:
            raise FloatingPointError("second microbatch failed")
        return objective(logits, labels)

    engine["loss"].side_effect = loss
    with pytest.raises(FloatingPointError, match="second microbatch"):
        training.run_sft(config(sft_bundle), sft_bundle["output"])
    result = json.loads(next(sft_bundle["output"].glob("*/training.json")).read_text())
    assert result["input_tokens_forward"] == 8 and result["backward_microbatches"] == 1
    assert result["optimizer_steps"] == 0 and result["cost_incomplete"] is True


def test_gradient_checkpointing_configuration_is_applied(
    sft_bundle: dict[str, Path],
    engine: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = engine["model"]
    checkpointing = Mock(wraps=model.gradient_checkpointing_enable)
    monkeypatch.setattr(model, "gradient_checkpointing_enable", checkpointing)
    result = training.run_sft(
        replace(config(sft_bundle), gradient_checkpointing=True),
        sft_bundle["output"],
        max_steps=1,
    )
    checkpointing.assert_called_once_with(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    assert (
        model.config.use_cache is False and result["parameter_dtype"] == "torch.float32"
    )


def test_safe_tensor_slice_reader_used_by_gpu_test_works_on_cpu(tmp_path: Path) -> None:
    from safetensors.torch import save_file

    from tests.integration.test_gpu_sft import _embedding_slice

    value = torch.arange(400).reshape(20, 20).float()
    save_file({"model.embed_tokens.weight": value}, tmp_path / "model.safetensors")
    torch.testing.assert_close(_embedding_slice(tmp_path), value[:16, :16])


def test_real_sft_loss_and_gradients_match_transformers_on_cpu(
    cpu_model: PreTrainedModel,
) -> None:
    from algos.sft_data import SFTCollator, SFTExample

    # 真正使用刚实现的两个核心；混合回答长度且 pad 与 EOS 同 ID。
    batch = SFTCollator(4)(
        [
            SFTExample("a", [1, 2, 3, 4], 2),
            SFTExample("b", [1, 2, 4], 2),
        ]
    )
    inputs = {key: value for key, value in batch.items() if key != "labels"}
    logits = cpu_model(**inputs, use_cache=False).logits
    loss = sft.compute_sft_loss(logits, batch["labels"])
    loss.backward()
    gradients = {
        name: parameter.grad.clone() for name, parameter in cpu_model.named_parameters()
    }
    cpu_model.zero_grad(set_to_none=True)

    reference = cpu_model(**inputs, labels=batch["labels"], use_cache=False).loss
    reference.backward()
    torch.testing.assert_close(loss, reference)
    for name, parameter in cpu_model.named_parameters():
        torch.testing.assert_close(
            gradients[name], parameter.grad, rtol=1e-5, atol=1e-7
        )


def test_cpu_training_loop_uses_real_mask_and_sft_loss(
    sft_bundle: dict[str, Path],
    sft_tokenizer: Mock,
    cpu_model: PreTrainedModel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 只替换本地大模型加载与分词器，不替换 mask/loss/核心预检。
    monkeypatch.setattr(
        training.AutoTokenizer, "from_pretrained", Mock(return_value=sft_tokenizer)
    )
    monkeypatch.setattr(
        training, "load_initial", Mock(return_value=({}, sft_tokenizer, cpu_model))
    )
    original = {
        name: parameter.detach().clone()
        for name, parameter in cpu_model.named_parameters()
    }
    summary = training.run_sft(config(sft_bundle), sft_bundle["output"])
    assert summary["status"] == "completed" and summary["optimizer_steps"] == 3
    assert (
        summary["input_tokens_forward"] == 20
        and summary["supervised_tokens_forward"] == 10
    )
    assert summary["last_completed_step_metrics"]["train/gradient_norm"] > 0
    assert any(
        not torch.equal(original[name], parameter)
        for name, parameter in cpu_model.named_parameters()
    )
    checkpoint = Path(summary["run_directory"]) / summary["final_checkpoint"]
    assert (checkpoint / "model.safetensors").is_file()
