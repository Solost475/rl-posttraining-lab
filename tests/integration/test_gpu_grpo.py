"""可选 GPU 集成测试：验证真实 RTX 5070 Ti 上在线 GRPO Rollout、CPU 卸载 ref 模型与两步更新。"""

from dataclasses import replace
from pathlib import Path

import pytest

from algos.grpo_training import load_grpo_config, run_grpo
from monitor.sft_monitor import SFTMonitoringConfig
from rollout.checkpoints import read_checkpoint

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.gpu
def test_gpu_grpo_two_rollout_steps_and_checkpoint(gpu_report_dir: Path) -> None:
    config = load_grpo_config(PROJECT_ROOT / "configs" / "grpo_gsm8k_seed42.yaml")
    config = replace(
        config,
        tracking_config=None,
        prompts_per_step=2,
        group_size=4,
        rollout_steps=2,
        max_new_tokens=128,
        num_iterations=2,
        kl_beta=0.04,
        ref_model_offload_to_cpu=True,
        checkpoint_every_steps=0,
        monitoring=SFTMonitoringConfig(
            evaluate_on_start=False,
            validation_every_steps=0,
            generation_every_steps=0,
            diagnostics_every_steps=1,
            final_evaluation=False,
        ),
    )
    summary = run_grpo(
        config,
        gpu_report_dir / "grpo",
        limit=8,
        max_steps=2,
    )
    assert summary["status"] == "completed"
    assert summary["rollout_steps_completed"] == 2
    assert summary["optimizer_steps"] == 4
    assert summary["rollout_generations_total"] == 16
    assert summary["rollout_tokens_total"] > 0
    assert summary["peak_memory_allocated_bytes"] > 0
    ckpt_path = (
        Path(summary["run_directory"]) / summary["final_checkpoint"] / "checkpoint.json"
    )
    verified = read_checkpoint(ckpt_path, PROJECT_ROOT / "data" / "initial_model.json")
    assert verified["algorithm"] == "GRPO"
