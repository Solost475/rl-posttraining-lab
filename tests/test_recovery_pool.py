"""E9 只用合成训练题测试分片、条件采样和同题负例匹配。"""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from eval.gsm8k import sha256_file
from rollout import recovery


@pytest.fixture
def plan(sft_bundle: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = sft_bundle["config"].parent
    splits = json.loads(sft_bundle["manifest"].read_text())["splits"]
    base = yaml.safe_load(sft_bundle["evaluation"].read_text())
    (folder / "sampling.yaml").write_text(
        yaml.safe_dump(
            {
                "evaluation_config": sft_bundle["evaluation"].name,
                "tracking_config": None,
                "num_samples": 3,
                "batch_size": 1,
            }
        )
    )
    (folder / "training.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "provisional": False,
                "optimizer_steps": 2,
                "final_checkpoint": "snapshot",
            }
        )
    )
    log = folder / "rollout_summary.jsonl"
    log.write_text('{"question_id":"gsm8k-train-00000"}' + "\n")
    checkpoint = {
        "revision": "c" * 64,
        "initial_revision": "b" * 40,
        "optimizer_step": 2,
        "training_seed": 42,
        "provenance": {
            "provisional": False,
            "planned_optimizer_steps": 2,
            "planned_rollout_steps": 1,
            "training_parameters": {"prompts_per_step": 1},
            "train_sha256": splits["train"]["sha256"],
            "validation_sha256": splits["validation"]["sha256"],
            "prompt_template": base["prompt_template"],
        },
    }
    monkeypatch.setattr(recovery, "read_checkpoint", Mock(return_value=checkpoint))
    path = folder / "recovery.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "sampling_config": "sampling.yaml",
                "source_run": ".",
                "checkpoint_sha256": checkpoint["revision"],
                "rollout_sha256": sha256_file(log),
                "pilot_size": 3,
                "greedy_batch_size": 3,
                "max_negative_token_gap": 4,
            }
        )
    )
    return path


def test_recovery_disjoint_partitions_and_fingerprints(
    plan: Path, tmp_path: Path
) -> None:
    def ids(part: str) -> list[str]:
        return recovery.build_recovery_pool(plan, tmp_path, dry_run=True, part=part)[
            "question_ids"
        ]

    pilot = ids("pilot")
    rest = ids("remainder")
    assert ids("pilot") == pilot
    assert len(pilot) == 3 and len(rest) == 1
    assert set(pilot + rest) == {f"gsm8k-train-{i:05d}" for i in range(1, 5)}
    (plan.parent / "rollout_summary.jsonl").write_text("")
    with pytest.raises(ValueError, match="rollout log fingerprint"):
        ids("pilot")


def generation(answer: str, i: int = 0, tokens: int = 10) -> dict:
    return {
        "generated_text": rf"\boxed{{{answer}}}",
        "generated_tokens": tokens,
        "generation_seconds": 0.5,
        "sample_index": i,
        "truncated": False,
    }


def test_recovery_only_samples_errors_and_accounts_for_discards(
    plan: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pool_loaders: tuple[Mock, Mock],
) -> None:
    calls = Mock(
        side_effect=[
            [[generation("5")], [generation("2")], [generation("0")]],
            [[generation("2.0"), generation("5", 1), generation("3", 2, 14)]],
            [[generation("5"), generation("7", 1, 15), generation("8", 2, 20)]],
        ]
    )
    monkeypatch.setattr(recovery.hf_backend, "generate_grouped", calls)
    monkeypatch.setattr(
        recovery.hf_backend, "load_local_model", Mock(return_value=({}, None, None))
    )
    summary = recovery.build_recovery_pool(plan, tmp_path)
    assert [c.kwargs["num_samples"] for c in calls.call_args_list] == [1, 3, 3]
    greedy_prompts = calls.call_args_list[0].args[2]
    assert [c.args[2][0] for c in calls.call_args_list[1:]] == greedy_prompts[1:]
    assert summary["reason_counts"] == {
        "greedy_correct": 1,
        "included": 1,
        "length_gap": 1,
    }
    assert summary["greedy_errors"] == summary["recoverable_questions"] == 2
    assert summary["known_generated_tokens_total"] == 109
    assert summary["selected_tokens"] == 34 and summary["discarded_tokens"] == 75
    records = list(
        map(json.loads, next(tmp_path.glob("recovery-*/selection.jsonl")).open())
    )
    assert records[1]["sampled_rejected_index"] == 2 and records[1]["chosen_index"] == 1


def test_recovery_marks_unreturned_generation_cost_unknown(
    plan: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = Mock(
        side_effect=[
            [[generation("2")], [generation("5")], [generation("5")]],
            RuntimeError("interrupted"),
        ]
    )
    monkeypatch.setattr(recovery.hf_backend, "generate_grouped", calls)
    monkeypatch.setattr(
        recovery.hf_backend, "load_local_model", Mock(return_value=({}, None, None))
    )
    with pytest.raises(RuntimeError, match="interrupted"):
        recovery.build_recovery_pool(plan, tmp_path)
    summary = json.loads(next(tmp_path.glob("recovery-*/summary.json")).read_text())
    assert summary["status"] == "failed" and summary["cost_incomplete"]
    assert summary["known_generated_tokens_total"] == 30
    assert summary["costs"]["attempted_generations"] == 6
    assert summary["costs"]["successful_generations"] == 3
