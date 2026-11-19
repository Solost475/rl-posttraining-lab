"""显式启用的两步训练接线检查；不等于 16 题过拟合或完整方法验收。"""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from safetensors import safe_open

from algos.sft_training import load_sft_config, run_sft
from monitor.sft_monitor import SFTMonitoringConfig
from rollout.hf_backend import read_initial_manifest

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _embedding_slice(directory: Path) -> torch.Tensor:
    for path in sorted(directory.glob("*.safetensors")):
        with safe_open(path, framework="pt", device="cpu") as tensors:
            names = tensors.keys()
            if "model.embed_tokens.weight" in names:
                return tensors.get_slice("model.embed_tokens.weight")[:16, :16].float()
    raise AssertionError("Qwen embedding tensor is missing")


@pytest.mark.gpu
def test_gpu_sft_updates_and_saves_without_touching_initial(
    gpu_manifest: Path, gpu_report_dir: Path
) -> None:
    config = replace(
        load_sft_config(PROJECT_ROOT / "configs" / "sft_gsm8k_seed42.yaml"),
        tracking_config=None,
        epochs=2,
        gradient_accumulation_steps=1,
        monitoring=SFTMonitoringConfig(
            validation_every_steps=1,
            validation_limit=4,
            generation_every_steps=2,
            generation_examples=1,
            evaluate_on_start=True,
        ),
    )
    # 该配置使用正式的固定 Initial；非默认 manifest 不能被静默忽略。
    evaluation = json.loads(gpu_manifest.read_text(encoding="utf-8"))
    initial = read_initial_manifest(PROJECT_ROOT / "data" / "initial_model.json")
    assert evaluation == initial, (
        "SFT integration currently uses the shared default Initial"
    )
    original = _embedding_slice(Path(initial["local_path"]))
    summary = run_sft(config, gpu_report_dir / "sft", limit=2, max_steps=2)
    assert summary["status"] == "completed" and summary["optimizer_steps"] == 2
    checkpoint = Path(summary["run_directory"]) / summary["final_checkpoint"]
    updated = _embedding_slice(checkpoint)
    assert not torch.equal(original, updated)
    torch.testing.assert_close(
        _embedding_slice(Path(initial["local_path"])), original, rtol=0, atol=0
    )
    assert summary["peak_memory_allocated_bytes"] > 0
    assert summary["last_completed_step_metrics"]["train/gradient_norm"] > 0

    # 再走独立的 bf16 checkpoint 评测路径，不能误读 Initial。
    from eval.gsm8k import evaluate_validation, load_evaluation_config

    torch.cuda.empty_cache()
    evaluation_config = replace(
        load_evaluation_config(PROJECT_ROOT / "configs" / "eval_gsm8k.yaml"),
        checkpoint_manifest=checkpoint / "checkpoint.json",
        compute_validation_loss=True,
        tracking_config=None,
        report_root=None,
    )
    evaluated = evaluate_validation(
        evaluation_config, gpu_report_dir / "sft-evaluation", limit=2
    )
    assert evaluated["algorithm"] == "SFT" and evaluated["training_seed"] == 42
    assert evaluated["completed_examples"] == 2
    assert evaluated["validation_loss"]["examples"] == 2
    assert evaluated["validation_loss"]["loss"] >= 0
