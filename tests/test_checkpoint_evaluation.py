import json
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from transformers import PreTrainedModel

from algos import sft_training
from eval import gsm8k
from monitor.sft_monitor import SFTMonitoringConfig
from rollout import checkpoints
from scripts import evaluate, train_sft


@pytest.fixture
def saved(
    sft_bundle: dict[str, Path],
    sft_tokenizer: Mock,
    cpu_model: PreTrainedModel,
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    monkeypatch.setattr(
        sft_training.AutoTokenizer, "from_pretrained", Mock(return_value=sft_tokenizer)
    )
    prep = sft_training.run_sft(
        sft_training.load_sft_config(sft_bundle["config"]),
        sft_bundle["output"],
        dry_run=True,
    )
    return sft_training.save_checkpoint(
        cpu_model,
        sft_tokenizer,
        sft_bundle["output"] / "saved",
        step=3,
        provenance=prep,
    )


def test_trained_evaluation_includes_real_validation_loss_and_never_loads_initial(
    sft_bundle: dict[str, Path],
    sft_tokenizer: Mock,
    cpu_model: PreTrainedModel,
    saved: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    initial = Mock(side_effect=AssertionError("must not evaluate Initial"))
    monkeypatch.setattr(gsm8k, "load_initial", initial)
    load = Mock(
        return_value=(
            checkpoints.read_checkpoint(saved, sft_bundle["initial"]),
            sft_tokenizer,
            cpu_model,
        )
    )
    monkeypatch.setattr(checkpoints, "load_checkpoint", load)
    monkeypatch.setattr(
        gsm8k,
        "generate_once",
        Mock(
            return_value={
                "prompt": "test",
                "generated_text": r"\boxed{5}",
                "generated_tokens": 3,
                "generation_seconds": 0.01,
                "truncated": False,
                "max_new_tokens": 512,
                "do_sample": False,
                "num_beams": 1,
                "repetition_penalty": 1.0,
            }
        ),
    )
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", Mock(return_value=0))
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", Mock(return_value=0))
    monkeypatch.setattr("monitor.reporting.build_report", Mock(return_value={}))
    config = replace(
        gsm8k.load_evaluation_config(sft_bundle["evaluation"]),
        checkpoint_manifest=saved,
        compute_validation_loss=True,
    )
    result = gsm8k.evaluate_validation(config, sft_bundle["output"] / "eval")
    assert (
        result["algorithm"] == "SFT"
        and result["stage"] == "E1"
        and result["training_seed"] == 42
    )
    assert len(result["revision"]) == 64 and result["initial_revision"] == "b" * 40
    assert result["validation_loss"]["examples"] == 2
    assert result["validation_loss"]["supervised_tokens"] == 4
    assert result["validation_loss"]["loss"] > 0 and result["greedy_accuracy"] == 1
    assert result["generated_tokens_total"] == 6
    initial.assert_not_called()


def test_checkpoint_evaluation_rejects_wrong_validation_before_gpu(
    sft_bundle: dict[str, Path],
    saved: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record = json.loads(saved.read_text())
    record["provenance"]["validation_sha256"] = "wrong"
    saved.write_text(json.dumps(record))
    load = Mock()
    monkeypatch.setattr(checkpoints, "load_checkpoint", load)
    config = replace(
        gsm8k.load_evaluation_config(sft_bundle["evaluation"]),
        checkpoint_manifest=saved,
    )
    with pytest.raises(ValueError, match="membership"):
        gsm8k.evaluate_validation(config, sft_bundle["output"] / "eval")
    load.assert_not_called()


def test_evaluate_cli_passes_checkpoint_and_validation_loss(
    sft_bundle: dict[str, Path], saved: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = Mock()
    monkeypatch.setattr(evaluate, "evaluate_validation", run)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate.py",
            "--config",
            str(sft_bundle["evaluation"]),
            "--checkpoint",
            str(saved),
            "--validation-loss",
        ],
    )
    evaluate.main()
    config = run.call_args.args[0]
    assert config.checkpoint_manifest == saved and config.compute_validation_loss


def test_train_cli_automatically_evaluates_exact_new_checkpoint(
    sft_bundle: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    config = replace(
        sft_training.load_sft_config(sft_bundle["config"]),
        monitoring=SFTMonitoringConfig(final_evaluation=True),
    )
    monkeypatch.setattr(train_sft, "load_sft_config", Mock(return_value=config))
    monkeypatch.setattr(
        train_sft,
        "run_sft",
        Mock(
            return_value={
                "run_directory": str(sft_bundle["output"]),
                "final_checkpoint": "checkpoints/step-000003",
            }
        ),
    )
    sft_bundle["output"].mkdir()
    run = Mock(
        return_value={
            "run_directory": "eval-output",
            "greedy_accuracy": 0.5,
            "validation_loss": {"loss": 1.2},
        }
    )
    monkeypatch.setattr(gsm8k, "evaluate_validation", run)
    clear = Mock()
    monkeypatch.setattr(torch.cuda, "empty_cache", clear)
    monkeypatch.setattr(sys, "argv", ["train_sft.py"])
    train_sft.main()
    actual = run.call_args.args[0]
    assert (
        actual.checkpoint_manifest
        == sft_bundle["output"] / "checkpoints/step-000003/checkpoint.json"
    )
    assert actual.compute_validation_loss
    clear.assert_called_once()


def test_provisional_training_does_not_automatically_launch_full_benchmark(
    sft_bundle: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    config = replace(
        sft_training.load_sft_config(sft_bundle["config"]),
        monitoring=SFTMonitoringConfig(final_evaluation=True),
    )
    monkeypatch.setattr(train_sft, "load_sft_config", Mock(return_value=config))
    monkeypatch.setattr(train_sft, "run_sft", Mock(return_value={"provisional": True}))
    run = Mock()
    monkeypatch.setattr(gsm8k, "evaluate_validation", run)
    monkeypatch.setattr(sys, "argv", ["train_sft.py", "--limit", "2"])
    train_sft.main()
    run.assert_not_called()


def test_post_training_evaluation_failure_preserves_training_and_writes_receipt(
    sft_bundle: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    config = replace(
        sft_training.load_sft_config(sft_bundle["config"]),
        monitoring=SFTMonitoringConfig(final_evaluation=True),
    )
    sft_bundle["output"].mkdir()
    monkeypatch.setattr(train_sft, "load_sft_config", Mock(return_value=config))
    monkeypatch.setattr(
        train_sft,
        "run_sft",
        Mock(
            return_value={
                "run_directory": str(sft_bundle["output"]),
                "final_checkpoint": "checkpoints/step-000003",
            }
        ),
    )
    monkeypatch.setattr(torch.cuda, "empty_cache", Mock())
    monkeypatch.setattr(
        gsm8k,
        "evaluate_validation",
        Mock(side_effect=RuntimeError("evaluation failed")),
    )
    monkeypatch.setattr(sys, "argv", ["train_sft.py"])
    with pytest.raises(RuntimeError, match="evaluation failed"):
        train_sft.main()
    receipt = json.loads((sft_bundle["output"] / "evaluation_receipt.json").read_text())
    assert receipt["status"] == "training_completed_evaluation_failed"
