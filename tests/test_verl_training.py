"""E8 产物与日志验收通过普通 CPU 环境测试，无需启动 Ray 或加载模型。"""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from scripts.train_verl import ROOT, log_steps, training_plan, verify_run


def test_full_verl_budget_preserves_both_complete_validation_rounds() -> None:
    config = ROOT / "configs/verl_grpo_gsm8k_seed42.yaml"
    settings, scope = training_plan(config, full=True, max_steps=None)
    trainer = settings["trainer"]
    assert scope == "full"
    assert trainer["val_before_train"]
    assert trainer["test_freq"] == trainer["total_training_steps"] == 925
    assert trainer["save_freq"] == 150
    assert (
        925
        * settings["data"]["train_batch_size"]
        * settings["actor_rollout_ref"]["rollout"]["n"]
        == 29_600
    )
    assert 925 * settings["actor_rollout_ref"]["actor"]["ppo_epochs"] == 1850
    pilot, scope = training_plan(config, full=False, max_steps=None)
    assert scope == "pilot" and pilot["trainer"]["total_training_steps"] == 32
    smoke, scope = training_plan(config, full=False, max_steps=2)
    assert scope == "smoke" and not smoke["trainer"]["val_before_train"]


def test_verl_keeps_optimizer_and_rollout_steps_separate(tmp_path: Path) -> None:
    tracker = Mock()
    metrics = tmp_path / "metrics.jsonl"
    metrics.write_text('{"step":0,"data":{}}\n{"step":1,"data":{"actor/loss":0.1}}\n')
    updates = tmp_path / "optimizer.jsonl"
    updates.write_text('{"optimizer_step":1,"lr":0.0}\n')
    # 尚未写完两个 epoch 时只同步第 0 步验证。
    assert log_steps(tmp_path, tracker, -1, 2) == 0
    with updates.open("a") as stream:
        print('{"optimizer_step":2,"lr":0.01}', file=stream)
    assert log_steps(tmp_path, tracker, 0, 2) == 1
    tracker.log_metrics.assert_called_with(
        {"actor/loss": 0.1, "train/optimizer_step": 2, "train/rollout_step": 1}, step=1
    )
    assert log_steps(tmp_path, tracker, 1, 2) == 1
    assert tracker.log_metrics.call_count == 2


def test_verl_checks_membership_and_recomputes_validation(tmp_path: Path) -> None:
    meta = {
        "steps": 1,
        "settings": {"actor_rollout_ref": {"rollout": {"n": 2}}},
        "training_order": ["train-a"],
        "validation_order": ["val-b", "val-c"],
        "validation_questions": 2,
        "provisional": False,
    }
    key = "val-core/gsm8k/acc/mean@1"
    metrics = [
        {"step": 0, "data": {key: 0.5}},
        {
            "step": 1,
            "data": {
                key: 1.0,
                "actor/loss": 0.1,
                "actor/grad_norm": 0.2,
                "actor/kl_loss": 0.0,
            },
        },
    ]
    (tmp_path / "metrics.jsonl").write_text(
        "".join(json.dumps(x) + "\n" for x in metrics)
    )
    (tmp_path / "optimizer.jsonl").write_text('{"optimizer_step":1,"lr":0.01}\n')
    checkpoint = tmp_path / "checkpoints/global_step_1/actor/huggingface"
    checkpoint.mkdir(parents=True)
    (checkpoint / "model.safetensors").write_bytes(b"test")
    samples = [
        {"split": "validation", "id": "val-b", "reward": 0},
        {"split": "validation", "id": "val-c", "reward": 1},
        {"split": "train", "id": "train-a", "reward": 1},
        {"split": "train", "id": "train-a", "reward": 0},
        {"split": "validation", "id": "val-c", "reward": 1},
        {"split": "validation", "id": "val-b", "reward": 1},
    ]

    def check() -> dict:
        (tmp_path / "samples.jsonl").write_text(
            "".join(json.dumps(x) + "\n" for x in samples)
        )
        return verify_run(tmp_path, meta, 1)

    assert check()["validation_accuracy"] == [0.5, 1.0]
    samples[-1]["reward"] = 0
    with pytest.raises(ValueError, match="score"):
        check()
    samples[-1]["id"] = "val-c"
    with pytest.raises(ValueError, match="membership"):
        check()
