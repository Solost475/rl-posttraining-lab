"""真实单卡 GPU 集成检查（显式 --run-gpu 才执行）：2 步 PPO（Value Head + GAE）精度与显存验收。"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from algos.ppo_training import load_ppo_config, run_ppo
from eval.gsm8k import load_evaluation_config
from monitor.sft_monitor import SFTMonitoringConfig
from rollout.checkpoints import read_checkpoint

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.gpu
def test_gpu_ppo_two_steps_precision_and_checkpoint(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.fail("CUDA must be available when --run-gpu is explicitly requested")

    config = load_ppo_config(PROJECT_ROOT / "configs" / "ppo_gsm8k_seed42.yaml")
    config = replace(
        config,
        tracking_config=None,
        prompts_per_step=2,
        group_size=4,
        rollout_steps=2,
        max_new_tokens=64,
        num_iterations=2,
        checkpoint_every_steps=0,
        monitoring=SFTMonitoringConfig(
            evaluate_on_start=False,
            validation_every_steps=0,
            generation_every_steps=0,
            final_evaluation=False,
        ),
    )

    out_dir = PROJECT_ROOT / "outputs" / "integration" / "ppo"
    summary = run_ppo(config, out_dir, limit=8, max_steps=2)
    assert summary["status"] == "completed"
    assert summary["rollout_steps_completed"] == 2
    assert summary["optimizer_steps"] == 4
    assert summary["nonfinite_loss_events"] == 0
    assert summary["nonfinite_gradient_events"] == 0
    assert summary["peak_memory_reserved_bytes"] < 15 * 1024**3

    run_dir = Path(summary["run_directory"])
    rows = [
        json.loads(line)
        for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 2
    assert rows[0]["train/kl_mean"] < 1e-3
    assert "train/value_loss" in rows[0]
    assert "train/explained_variance" in rows[0]
    assert abs(rows[0]["train/value_mean"] - 0.5) < 1e-4
    assert rows[0]["train/value_loss"] < 0.5
    assert rows[0]["train/actor_grad_norm"] < 20.0
    assert rows[0]["train/critic_grad_norm"] < 5.0

    eval_cfg = load_evaluation_config(config.evaluation_config)
    ckpt = run_dir / summary["final_checkpoint"] / "checkpoint.json"
    loaded = read_checkpoint(ckpt, eval_cfg.model_manifest)
    assert loaded["algorithm"] == "PPO"
    assert (run_dir / "value_heads" / "step-000004.pt").is_file()
