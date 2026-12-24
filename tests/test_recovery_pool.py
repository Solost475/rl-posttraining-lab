"""用合成题检查 E9 采样和 E10 独立起点、正例一致性与负例选择。"""

import copy
import json
import math
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml
from transformers import PreTrainedModel

from algos import recovery_dataset
from eval.gsm8k import sha256_file
from rollout import checkpoints, recovery
from scripts.train_recovery import train_arm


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


def test_e10_replays_frozen_triplets_from_grpo_for_each_arm(
    plan: Path,
    tmp_path: Path,
    sft_bundle: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
    sft_tokenizer: Mock,
    cpu_model: PreTrainedModel,
    pool_loaders: tuple[Mock, Mock],
) -> None:
    def pointer(path: Path) -> dict:
        return {"path": str(path), "sha256": sha256_file(path)}

    def generate(
        tokenizer: object,
        model: object,
        prompts: list[str],
        *,
        do_sample: bool,
        **kwargs: object,
    ) -> list:
        answers = ["5", "3", "2"] if do_sample else ["2"]
        return [
            [dict(generation(a, i), prompt=p) for i, a in enumerate(answers)]
            for p in prompts
        ]

    # 复用两个真实分片的写入流程，只替换推理和权重来源。
    snapshot = tmp_path / "snapshot"
    snapshot.write_text("frozen")
    ckpt = recovery.read_checkpoint.return_value
    ckpt.update(revision=sha256_file(snapshot), local_path=str(tmp_path))
    raw = yaml.safe_load(plan.read_text())
    raw["checkpoint_sha256"] = ckpt["revision"]
    plan.write_text(yaml.safe_dump(raw))
    monkeypatch.setattr(recovery_dataset, "read_checkpoint", recovery.read_checkpoint)
    monkeypatch.setattr(recovery.hf_backend, "generate_grouped", generate)
    loader = Mock(return_value=({}, None, None))
    monkeypatch.setattr(recovery.hf_backend, "load_local_model", loader)
    parts = {}
    indices = []
    positives = []
    for part in ("pilot", "remainder"):
        s = recovery.build_recovery_pool(plan, tmp_path, part=part)
        directory = next(tmp_path.glob(f"recovery-{part}-*"))
        parts[part] = {"summary": pointer(directory / "summary.json")}
        for q in json.loads((directory / "preparation.json").read_text())[
            "question_ids"
        ]:
            indices.append([q, 0, 1])
            positives.append([q, generation("5")["generated_text"]])
    ledger = {
        "stage": "E9",
        "status": "verified",
        "source_checkpoint": pointer(snapshot),
        "source_training_run_id": None,
        "source_rollouts": pointer(tmp_path / "rollout_summary.jsonl"),
        "train_sha256": s["train_sha256"],
        "validation_sha256": s["validation_sha256"],
        "parts": parts,
        "total_questions": 4,
        "included_triplets": 4,
        "selection_seed": 42,
        "max_negative_token_gap": 4,
        "index_sha256": recovery_dataset._digest(indices),
        "chosen_sha256": recovery_dataset._digest(positives),
        "costs": {
            "known_generated_tokens_total": 160,
            "known_generation_seconds_total": 8,
        },
    }
    pool = tmp_path / "full.yaml"
    pool.write_text(yaml.safe_dump(ledger))
    config = tmp_path / "e10.yaml"
    settings = yaml.safe_load(sft_bundle["config"].read_text())
    settings.update(
        stage="E10",
        rollout_pool_summary=pool.name,
        dpo={"beta": 0.1, "ref_precompute_batch_size": 1},
        monitoring={"final_evaluation": False},
    )
    config.write_text(yaml.safe_dump(settings))
    monkeypatch.setattr(
        recovery_dataset.AutoTokenizer,
        "from_pretrained",
        Mock(return_value=sft_tokenizer),
    )
    loader.reset_mock()
    loader.side_effect = lambda source: ({}, sft_tokenizer, copy.deepcopy(cpu_model))
    chosen_hashes = set()
    for arm, algorithm in checkpoints.RECOVERY_ALGORITHMS.items():
        train_arm(config, tmp_path, arm, dry_run=False, track=False)
        loader.assert_called_with(ckpt)
        trained = next((tmp_path / arm).glob("*/training.json"))
        result = json.loads(trained.read_text())
        assert result["status"] == "completed" and result["optimizer_steps"] == 2
        assert (
            checkpoints.read_checkpoint(
                trained.parent / result["final_checkpoint"], sft_bundle["initial"]
            )["algorithm"]
            == algorithm
        )
        chosen_hashes.add(result["rollout_pool_provenance"]["encoded_chosen_sha256"])
        if arm != "rsft":
            pairs = list(map(json.loads, (trained.parent / "pairs.jsonl").open()))
            assert [p["id"] for p in pairs] == [row[0] for row in indices]
            assert {p["rejected_sample_index"] for p in pairs} == {
                1 if arm == "sampled" else 0
            }
            first = json.loads((trained.parent / "metrics.jsonl").open().readline())
            assert first["train/loss"] == pytest.approx(math.log(2))
    assert len(chosen_hashes) == 1 and loader.call_count == 3
    ledger["chosen_sha256"] = "0" * 64
    pool.write_text(yaml.safe_dump(ledger))
    with pytest.raises(ValueError, match="chosen fingerprint"):
        train_arm(config, tmp_path, "greedy", dry_run=True, track=False)
