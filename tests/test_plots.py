import json
from pathlib import Path

import pytest

from monitor.experiments import EvaluationRecord, wilson_interval
from monitor.plots import (
    compute_difficulty_breakdown,
    generate_report_plots,
    sort_registered_runs,
)

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _make_record(tmp_path: Path, name: str, outcomes: list[str]) -> EvaluationRecord:
    samples = [
        {
            "id": f"q-{idx}",
            "verification": {"outcome": outcome, "reward": int(outcome == "correct")},
        }
        for idx, outcome in enumerate(outcomes)
    ]
    total = len(outcomes)
    correct = sum(1 for item in outcomes if item == "correct")
    outcome_rows = []
    for key in ("correct", "incorrect", "format_failure", "parse_failure", "truncated"):
        count = sum(1 for item in outcomes if item == key)
        outcome_rows.append({"outcome": key, "count": count, "fraction": count / total})
    summary_path = tmp_path / f"{name}.json"
    samples_path = tmp_path / f"{name}.jsonl"
    summary_path.write_text("{}", encoding="utf-8")
    samples_path.write_text("", encoding="utf-8")
    return EvaluationRecord(
        summary_path=summary_path,
        samples_path=samples_path,
        summary={"mode": "validation", "provisional": False},
        samples=samples,
        statistics={
            "examples": total,
            "correct": correct,
            "greedy_accuracy": correct / total,
            "accuracy_95pct_wilson": wilson_interval(correct, total),
            "outcomes": outcome_rows,
            "length": {"mean": 250.0, "p95": 420.0, "total": 250 * total},
            "generation_seconds": 10.0,
            "elapsed_seconds": 12.0,
        },
        source_sha256="a" * 64,
        samples_sha256="b" * 64,
    )


def test_sort_registered_runs_follows_pipeline_order(tmp_path: Path) -> None:
    rec = _make_record(tmp_path, "r", ["correct", "incorrect"])
    entries = [
        ({"id": "7", "algorithm": "GRPO", "display_label": "GRPO"}, rec),
        ({"id": "4", "algorithm": "DPO"}, rec),
        ({"id": "6", "algorithm": "GRPO", "display_label": "GRPO-150"}, rec),
        ({"id": "2", "algorithm": "RSFT"}, rec),
        ({"id": "5", "algorithm": "CustomAlgo"}, rec),
        ({"id": "1", "algorithm": "Initial"}, rec),
        ({"id": "3", "algorithm": "RSFT-Matched"}, rec),
        ({"id": "0", "algorithm": "SFT"}, rec),
    ]
    ordered = [
        e.get("display_label", e["algorithm"]) for e, _ in sort_registered_runs(entries)
    ]
    assert ordered == [
        "Initial",
        "SFT",
        "RSFT",
        "RSFT-Matched",
        "DPO",
        "GRPO-150",
        "GRPO",
        "CustomAlgo",
    ]


def test_compute_difficulty_breakdown_and_mismatch_error(tmp_path: Path) -> None:
    rec = _make_record(
        tmp_path,
        "eval",
        ["correct", "incorrect", "correct", "truncated"],
    )
    diff_map = {"q-0": "easy", "q-1": "medium", "q-2": "hard", "q-3": "hard"}
    bd = compute_difficulty_breakdown(rec, diff_map)
    assert bd["easy"] == {"examples": 1, "correct": 1, "accuracy_pct": 100.0}
    assert bd["medium"] == {"examples": 1, "correct": 0, "accuracy_pct": 0.0}
    assert bd["hard"] == {"examples": 2, "correct": 1, "accuracy_pct": 50.0}

    with pytest.raises(ValueError, match="do not match"):
        compute_difficulty_breakdown(rec, {"q-0": "easy"})


def test_generate_report_plots_creates_all_five_pngs(tmp_path: Path) -> None:
    entries = [
        (
            {"id": "init", "algorithm": "Initial"},
            _make_record(
                tmp_path, "init", ["correct", "correct", "incorrect", "truncated"]
            ),
        ),
        (
            {"id": "dpo", "algorithm": "DPO"},
            _make_record(
                tmp_path, "dpo", ["correct", "correct", "correct", "incorrect"]
            ),
        ),
    ]
    diff_map = {"q-0": "easy", "q-1": "medium", "q-2": "hard", "q-3": "hard"}
    sampling_entry = {
        "sampling_metrics": {
            "num_samples_per_example": 4,
            "pass_at_k": {"1": 0.4, "2": 0.6, "4": 0.8},
            "effective_group_fraction": 0.75,
            "zero_variance_group_fraction": 0.25,
            "correct_count_histogram": [
                {"correct_count": 0, "examples": 1},
                {"correct_count": 1, "examples": 1},
                {"correct_count": 2, "examples": 1},
                {"correct_count": 3, "examples": 1},
                {"correct_count": 4, "examples": 0},
            ],
        }
    }
    dpo_metrics = tmp_path / "metrics.jsonl"
    rows = [
        {
            "train/optimizer_step": step,
            "train/loss": 0.69 - 0.02 * step,
            "train/rewards_accuracy": 0.5 + 0.03 * step,
            "train/rewards_margin": 0.1 * step,
            "train/rewards_chosen": -0.05 * step,
            "train/rewards_rejected": -0.15 * step,
        }
        for step in range(1, 10)
    ]
    dpo_metrics.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )

    grpo_metrics = tmp_path / "grpo_metrics.jsonl"
    grpo_rows = [
        {
            "train/rollout_step": step,
            "train/optimizer_step": step * 2,
            "cost/rollout_generations": step * 32,
            "train/reward_mean": 0.4 + 0.02 * step,
            "train/kl_mean": 0.005 * step,
            "train/policy_entropy": 0.30 - 0.005 * step,
            "train/mean_response_tokens": 300.0 - 2.0 * step,
        }
        for step in range(1, 10)
    ]
    grpo_metrics.write_text(
        "\n".join(json.dumps(r) for r in grpo_rows) + "\n", encoding="utf-8"
    )

    ppo_metrics = tmp_path / "ppo_metrics.jsonl"
    ppo_rows = [
        {
            "train/rollout_step": step,
            "train/optimizer_step": step * 2,
            "cost/rollout_generations": step * 32,
            "train/reward_mean": 0.5 + 0.02 * step,
            "train/explained_variance": 0.02 * step,
            "train/value_loss": 0.12 - 0.003 * step,
            "train/kl_mean": 0.005 * step,
        }
        for step in range(1, 10)
    ]
    ppo_metrics.write_text(
        "\n".join(json.dumps(r) for r in ppo_rows) + "\n", encoding="utf-8"
    )

    dapo_metrics = tmp_path / "dapo_metrics.jsonl"
    dapo_rows = [
        {
            "train/rollout_step": step,
            "train/optimizer_step": step * 2,
            "cost/rollout_generations": step * 32,
            "train/reward_mean": 0.55 + 0.01 * step,
            "train/mean_response_tokens": 290.0 - 2.0 * step,
            "train/policy_entropy": 0.22 - 0.01 * step,
            "train/clip_fraction": 0.001 * step,
            "train/clip_high_fraction": 0.0003 * step,
        }
        for step in range(1, 10)
    ]
    dapo_metrics.write_text(
        "\n".join(json.dumps(r) for r in dapo_rows) + "\n", encoding="utf-8"
    )

    plots_dir = tmp_path / "plots"
    generated = generate_report_plots(
        entries,
        plots_dir,
        sampling_entry=sampling_entry,
        difficulty_map=diff_map,
        dpo_metrics_jsonl=dpo_metrics,
        grpo_metrics_jsonl=grpo_metrics,
        ppo_metrics_jsonl=ppo_metrics,
        dapo_metrics_jsonl=dapo_metrics,
    )
    assert set(generated) == {
        "overall_accuracy",
        "outcomes_and_length",
        "difficulty_stratification",
        "initial_pass_at_k",
        "dpo_training_dynamics",
        "grpo_training_dynamics",
        "ppo_training_dynamics",
        "dapo_training_dynamics",
    }
    for path in generated.values():
        assert path.exists()
        assert path.read_bytes().startswith(PNG_MAGIC)
