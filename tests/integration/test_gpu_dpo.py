"""可选 GPU 集成测试：验证真实 RTX 5070 Ti 上 DPO 预计算参考 logp、两步优化与峰值显存。"""

from dataclasses import replace
from pathlib import Path

import pytest

from algos.dpo_training import load_dpo_config, run_dpo
from monitor.sft_monitor import SFTMonitoringConfig
from rollout.checkpoints import read_checkpoint

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.gpu
def test_gpu_dpo_two_steps_and_checkpoint_verification(gpu_report_dir: Path) -> None:
    config = load_dpo_config(PROJECT_ROOT / "configs" / "dpo_gsm8k_seed42.yaml")
    config = replace(
        config,
        tracking_config=None,
        gradient_accumulation_steps=2,
        checkpoint_every_steps=0,
        monitoring=SFTMonitoringConfig(
            evaluate_on_start=False,
            validation_every_steps=0,
            generation_every_steps=0,
            diagnostics_every_steps=1,
            final_evaluation=False,
        ),
    )
    # 前 16 道训练题中含足够 mixed 组以完成 2 个真实 GPU 优化步（共 4 对样本）
    summary = run_dpo(
        config,
        gpu_report_dir / "dpo",
        limit=16,
        max_steps=2,
    )
    assert summary["status"] == "completed"
    assert summary["optimizer_steps"] == 2
    assert summary["ref_precompute_pairs"] >= 4
    assert summary["peak_memory_allocated_bytes"] > 0
    ckpt_path = (
        Path(summary["run_directory"]) / summary["final_checkpoint"] / "checkpoint.json"
    )
    verified = read_checkpoint(ckpt_path, PROJECT_ROOT / "data" / "initial_model.json")
    assert verified["algorithm"] == "DPO"
