"""干净检出与串行核心实验的离线入口。"""

import csv
import json
import sys
from pathlib import Path

import pytest
import yaml

from scripts import make_final_report, make_report, run_core


@pytest.mark.parametrize("final", [False, True])
def test_clean_checkout_exports_only_recorded_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, final: bool
) -> None:
    entry = {
        "id": "eval",
        "algorithm": "Initial",
        "evaluation_seed": 42,
        "source": {
            "summary": "local.json",
            "samples": "samples.jsonl",
            "summary_sha256": "a" * 64,
        },
        "statistics": {"examples": 5, "correct": 3, "greedy_accuracy": 0.6},
    }
    if final:
        entry.update(benchmark="gsm8k_test", evaluation_scope="final_test")
        module = make_final_report
        directory = tmp_path / "final_runs/gsm8k_test"
        name = "final_registry.csv"
    else:
        module = make_report
        directory = tmp_path / "runs"
        name = "validation_registry.csv"
    directory.mkdir(parents=True)
    (directory / "initial.yaml").write_text(yaml.safe_dump(entry))
    monkeypatch.setattr(module, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(
        sys, "argv", [module.__name__, "--report-root", str(tmp_path), "--no-plots"]
    )
    module.main()
    with (tmp_path / "outputs/reports" / name).open(encoding="utf-8-sig") as f:
        (row,) = csv.DictReader(f)
    assert row["greedy_accuracy"] == "0.6"
    assert row["training_seed"] == row["pass_at_8"] == ""
    assert "delta_vs_initial_pp" not in row

    # 部分文件丢失仍走原始数据校验路径，避免静默降级。
    (tmp_path / "samples.jsonl").touch()
    with pytest.raises(FileNotFoundError, match="local.json"):
        module.main()


def test_core_reuses_own_pool_and_grpo_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    commands = []

    def run(command: list[str], *, cwd: Path, check: bool) -> None:
        assert check and cwd == tmp_path
        assert "--no-track" in command and "--final" not in command
        commands.append(command)
        out = Path(command[command.index("--output-dir") + 1])
        if command[2] == "scripts/build_rollout_pool.py":
            pool = out / "unique" / "pool_summary.json"
            pool.parent.mkdir(parents=True)
            pool.touch()
        if out.name == "grpo":
            training = out / "grpo-train-unique" / "training.json"
            training.parent.mkdir(parents=True)
            training.write_text(
                json.dumps({"final_checkpoint": "checkpoints/step-000012"})
            )

    monkeypatch.setattr(run_core, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(run_core.subprocess, "run", run)
    monkeypatch.setattr(sys, "argv", ["run_core.py", "--no-track"])
    run_core.main()
    pool_paths = [
        Path(c[c.index("--pool-summary") + 1])
        for c in commands
        if "--pool-summary" in c
    ]
    assert len(pool_paths) == 3 and len(set(pool_paths)) == 1
    assert pool_paths[0].is_file()
    (checkpoint,) = [
        Path(c[c.index("--checkpoint") + 1]) for c in commands if "--checkpoint" in c
    ]
    assert checkpoint.parts[-3:] == ("grpo-train-unique", "checkpoints", "step-000012")
    assert len([c for c in commands if c[2].startswith("scripts/train_")]) == 10
