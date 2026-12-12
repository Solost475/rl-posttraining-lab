import copy
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from monitor import forge
from monitor.experiments import (
    comparable_evaluations,
    load_evaluation_record,
    percentile,
    record_local_stage,
    wilson_interval,
)


@pytest.fixture
def source(tmp_path: Path) -> Path:
    root = tmp_path / "outputs" / "evaluation"
    root.mkdir(parents=True)
    outcomes = ["correct", "incorrect", "format_failure", "parse_failure", "truncated"]
    lengths = [64, 128, 192, 256, 512]
    seconds = [0.5, 1.0, 1.5, 2.0, 4.0]
    samples = []
    for index, outcome in enumerate(outcomes):
        samples.append(
            {
                "id": f"question-{index}",
                "question": f"Question {index}",
                "reference_solution": "#### 5",
                "generation": {
                    "prompt": f"Question {index}: use boxed",
                    "generated_text": r"\boxed{5}",
                    "generated_tokens": lengths[index],
                    "generation_seconds": seconds[index],
                    "do_sample": False,
                    "num_beams": 1,
                    "repetition_penalty": 1.0,
                    "max_new_tokens": 512,
                    "truncated": outcome == "truncated",
                },
                "verification": {
                    "outcome": outcome,
                    "reward": int(outcome == "correct"),
                    "reference_answer": "5",
                    "extracted_answer": "5",
                },
            }
        )
    (root / "samples.jsonl").write_text(
        "".join(json.dumps(item) + "\n" for item in samples), encoding="utf-8"
    )
    summary = {
        "status": "completed",
        "mode": "validation",
        "provisional": False,
        "completed_examples": 5,
        "generated_tokens_total": sum(lengths),
        "generation_seconds_total": sum(seconds),
        "elapsed_seconds": 10.0,
        "outcome_counts": {outcome: 1 for outcome in outcomes},
        "greedy_accuracy": 0.2,
        "samples_file": "samples.jsonl",
        "validation_sha256": "same-validation",
        "evaluation_parameters": {
            "seed": 42,
            "max_new_tokens": 512,
            "prompt_template": "{question}: use boxed",
            "absolute_tolerance": "1/1000000",
            "do_sample": False,
        },
        "fingerprints": {
            "verifier_config": "a" * 64,
            "verifier_implementation": "b" * 64,
        },
        "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
        "revision": "c" * 40,
        "data_source": {"revision": "d" * 40},
        "local_path": "/private/local/model",
        "run_directory": "/private/local/run",
    }
    path = root / "validation.json"
    path.write_text(json.dumps(summary), encoding="utf-8")
    return path


def test_statistics_include_failure_cost_and_descriptive_interval(source: Path) -> None:
    record = load_evaluation_record(source)
    stats = record.statistics
    assert stats["examples"] == 5
    assert stats["length"]["total"] == 1152
    assert stats["length"]["median"] == 192
    assert stats["length"]["p95"] == pytest.approx(460.8)
    assert sum(item["length"]["total"] for item in stats["outcomes"]) == 1152
    assert sum(item["generation_seconds"] for item in stats["outcomes"]) == 9
    assert stats["accuracy_95pct_wilson"][0] < 0.2 < stats["accuracy_95pct_wilson"][1]
    assert stats["improvement_vs_previous_pp"] is None
    assert (
        sum(item["correct"] + item["not_correct"] for item in stats["length_bins_64"])
        == 5
    )


def test_empty_statistics_do_not_invent_values() -> None:
    assert percentile([], 0.95) is None
    assert wilson_interval(0, 0) is None


@pytest.mark.parametrize(
    "field,value",
    [
        ("generated_tokens_total", 1),
        ("greedy_accuracy", 0.9),
        ("completed_examples", 4),
    ],
)
def test_import_rejects_inconsistent_summary(
    source: Path, field: str, value: object
) -> None:
    summary = json.loads(source.read_text(encoding="utf-8"))
    summary[field] = value
    source.write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(ValueError):
        load_evaluation_record(source)


def test_protocol_mismatch_prevents_false_improvement(source: Path) -> None:
    initial = load_evaluation_record(source)
    current = copy.deepcopy(initial)
    current.summary["evaluation_parameters"]["max_new_tokens"] = 1024
    result = comparable_evaluations(initial, current)
    assert result["comparable"] is False
    assert result["accuracy_delta_pp"] is None


def test_missing_protocol_identity_is_not_assumed_equal(source: Path) -> None:
    initial = load_evaluation_record(source)
    current = copy.deepcopy(initial)
    initial.summary["fingerprints"] = {}
    current.summary["fingerprints"] = {}
    assert comparable_evaluations(initial, current)["comparable"] is False


def test_paired_changes_are_reported_without_causal_claim(source: Path) -> None:
    initial = load_evaluation_record(source)
    current = copy.deepcopy(initial)
    current.samples[0]["verification"].update(reward=0, outcome="incorrect")
    current.samples[1]["verification"].update(reward=1, outcome="correct")
    current.samples[2]["verification"].update(reward=1, outcome="correct")
    result = comparable_evaluations(initial, current)
    assert result["comparable"] is True
    assert result["improved_examples"] == 2
    assert result["regressed_examples"] == 1
    assert result["accuracy_delta_pp"] == 20.0
    assert "not causal" in result["interpretation"]


def test_stage_registry_preserves_notes_and_frozen_sources(
    source: Path, tmp_path: Path
) -> None:
    record = load_evaluation_record(source)
    arguments = {
        "report_root": tmp_path / "reports",
        "stage": "E0.4",
        "algorithm": "Initial",
        "run_id": "record-id",
        "run_name": "Initial-eval",
        "forge_url": "existing-run-url",
        "project_root": tmp_path,
    }
    path = record_local_stage(record, **arguments)
    note = tmp_path / "reports" / "notes" / "record-id.yaml"
    note.write_text("owner_note: keep this\n", encoding="utf-8")
    assert record_local_stage(record, **arguments) == path
    assert note.read_text(encoding="utf-8") == "owner_note: keep this\n"
    record.samples_sha256 = "changed"
    with pytest.raises(ValueError, match="cannot be overwritten"):
        record_local_stage(record, **arguments)


@pytest.fixture
def sdk(monkeypatch: pytest.MonkeyPatch) -> dict[str, Mock]:
    api = Mock()
    api._service_api.execute_graphql.return_value = {"project": {"access": "PRIVATE"}}
    uploaded = Mock()
    api.run.side_effect = [ValueError("Could not find run"), uploaded]
    run = Mock(id="fake-run", url="actual-run-url")
    artifact = Mock()
    monkeypatch.setattr(forge.wandb, "login", Mock(return_value=True))
    api_factory = Mock(return_value=api)
    init = Mock(return_value=run)
    monkeypatch.setattr(forge.wandb, "Api", api_factory)
    monkeypatch.setattr(forge.wandb, "init", init)
    monkeypatch.setattr(forge.wandb, "Table", Mock())
    monkeypatch.setattr(forge.wandb, "Histogram", Mock())
    monkeypatch.setattr(forge.wandb.plot, "bar", Mock())
    monkeypatch.setattr(forge.wandb, "Artifact", Mock(return_value=artifact))
    return {
        "api": api,
        "api_factory": api_factory,
        "run": run,
        "init": init,
        "artifact": artifact,
        "uploaded": uploaded,
    }


@pytest.fixture
def tracking_config() -> forge.ForgeConfig:
    return forge.ForgeConfig(True, forge.FORGE_API, "test-entity", "test-project")


def test_name_explains_stage_algorithm_job_and_seed() -> None:
    assert (
        forge.run_name(
            stage="E0.4",
            algorithm="Initial",
            job_type="eval",
            dataset="gsm8k-val500",
            evaluation_seed=42,
            suffix="import",
        )
        == "E0.4-Initial-eval-gsm8k-val500-es42-import"
    )
    assert (
        forge.run_name(
            stage="E1",
            algorithm="SFT",
            job_type="train",
            dataset="gsm8k",
            training_seed=7,
        )
        == "E1-SFT-train-gsm8k-ts7"
    )


def test_tracking_configuration_rejects_other_hosts(tmp_path: Path) -> None:
    path = tmp_path / "forge.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "enabled": True,
                "base_url": "https://not-forge.invalid",
                "entity": "owner",
                "project": "project",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="verified"):
        forge.load_forge_config(path)


def test_project_must_be_private_before_any_run_upload(
    sdk: dict[str, Mock], tracking_config: forge.ForgeConfig, tmp_path: Path
) -> None:
    sdk["api"]._service_api.execute_graphql.return_value = {
        "project": {"access": "OPEN"}
    }
    with pytest.raises(RuntimeError, match="PRIVATE"):
        forge.ForgeRun(
            tracking_config,
            stage="E0.4",
            algorithm="Initial",
            job_type="eval",
            dataset="gsm8k",
            run_id=None,
            run_config={},
            output_dir=tmp_path,
        )
    sdk["init"].assert_not_called()


def test_historical_import_disables_current_telemetry_and_waits_for_artifacts(
    source: Path,
    sdk: dict[str, Mock],
    tracking_config: forge.ForgeConfig,
    tmp_path: Path,
) -> None:
    record = load_evaluation_record(source)
    receipt = forge.import_evaluation(
        record,
        tracking_config,
        stage="E0.4",
        algorithm="Initial",
        output_dir=tmp_path / "sdk",
        notes="Historical import, not new training.",
    )
    arguments = sdk["init"].call_args.kwargs
    assert arguments["job_type"] == "eval"
    assert arguments["config"]["record_type"] == "historical_import"
    assert arguments["config"]["training_seed"] is None
    assert "api_key" not in arguments["config"]
    assert arguments["save_code"] is False
    assert arguments["settings"].x_disable_stats is True
    assert arguments["settings"].x_disable_meta is True
    assert arguments["settings"].x_disable_machine_info is True
    sdk["run"].log_artifact.return_value.wait.assert_called_once()
    sdk["run"].finish.assert_called_once_with(exit_code=0)
    assert receipt["already_imported"] is False
    assert sdk["run"].log.call_count >= 5
    sdk["uploaded"].summary.update.assert_called_once_with(
        {"provenance/import_complete": True}
    )
    assert receipt["url"] == "actual-run-url"


def test_repeat_import_does_not_create_another_run(
    source: Path,
    sdk: dict[str, Mock],
    tracking_config: forge.ForgeConfig,
    tmp_path: Path,
) -> None:
    record = load_evaluation_record(source)
    previous = Mock(name="previous")
    previous.name = "existing-run-name"
    previous.url = "existing-run-url"
    previous.config = {"stage": "E0.4", "algorithm": "Initial"}
    previous.summary = {
        "provenance/source_summary_sha256": record.source_sha256,
        "provenance/source_samples_sha256": record.samples_sha256,
        "provenance/import_complete": True,
    }
    sdk["api"].run.side_effect = None
    sdk["api"].run.return_value = previous
    receipt = forge.import_evaluation(
        record,
        tracking_config,
        stage="E0.4",
        algorithm="Initial",
        output_dir=tmp_path,
        notes="",
    )
    assert receipt["already_imported"] is True
    assert receipt["url"] == "existing-run-url"
    sdk["init"].assert_not_called()


def test_live_records_are_not_duplicated_as_historical_imports(
    source: Path,
    sdk: dict[str, Mock],
    tracking_config: forge.ForgeConfig,
    tmp_path: Path,
) -> None:
    record = load_evaluation_record(source)
    record.summary["forge_run_id"] = "existing-live-run"
    with pytest.raises(ValueError, match="tracked live"):
        forge.import_evaluation(
            record,
            tracking_config,
            stage="E0.4",
            algorithm="Initial",
            output_dir=tmp_path,
            notes="",
        )
    sdk["api_factory"].assert_not_called()
    sdk["init"].assert_not_called()


def test_training_metrics_use_real_optimizer_step_axis(
    sdk: dict[str, Mock], tracking_config: forge.ForgeConfig, tmp_path: Path
) -> None:
    tracker = forge.ForgeRun(
        tracking_config,
        stage="E1",
        algorithm="SFT",
        job_type="train",
        dataset="gsm8k",
        run_id=None,
        run_config={"training_seed": 42},
        output_dir=tmp_path,
    )
    tracker.log_metrics({"train/loss": 1.5}, step=7)
    sdk["run"].log.assert_called_once_with(
        {"train/loss": 1.5, "train/optimizer_step": 7}, step=7
    )
    # 在线训练按采样轮写日志，动态凑批时可连续两轮停在同一优化步。
    for rollout_step in (8, 9):
        metrics = {"train/rollout_step": rollout_step, "train/optimizer_step": 10}
        tracker.log_metrics(metrics, step=rollout_step)
        sdk["run"].log.assert_called_with(
            {"train/rollout_step": rollout_step, "train/optimizer_step": 10},
            step=rollout_step,
        )
    assert sdk["init"].call_args.kwargs["settings"].x_disable_stats is False
    tracker.close()


def test_evaluation_names_include_training_and_evaluation_seeds() -> None:
    assert (
        forge.run_name(
            stage="E1",
            algorithm="SFT",
            job_type="eval",
            dataset="gsm8k-val500",
            training_seed=7,
            evaluation_seed=42,
        )
        == "E1-SFT-eval-gsm8k-val500-ts7-es42"
    )


def test_disabled_tracking_does_not_authenticate_or_upload(
    sdk: dict[str, Mock], tmp_path: Path
) -> None:
    config = forge.ForgeConfig(False, forge.FORGE_API, "owner", "project")
    with pytest.raises(ValueError, match="disabled"):
        forge.ForgeRun(
            config,
            stage="E0.4",
            algorithm="Initial",
            job_type="eval",
            dataset="gsm8k",
            run_id=None,
            run_config={},
            output_dir=tmp_path,
        )
    sdk["api_factory"].assert_not_called()
    sdk["init"].assert_not_called()


def test_explicit_notes_update_does_not_relog_measurements(
    sdk: dict[str, Mock], tracking_config: forge.ForgeConfig
) -> None:
    public = Mock()
    public.summary = {"eval/accuracy": 0.618}
    sdk["api"].run.side_effect = None
    sdk["api"].run.return_value = public

    forge.update_stage_notes(
        tracking_config,
        "existing-run",
        "Observed facts; causal conclusions remain pending.",
    )

    assert public.notes == "Observed facts; causal conclusions remain pending."
    public.update.assert_called_once_with()
    assert public.summary == {"eval/accuracy": 0.618}
    sdk["init"].assert_not_called()
    sdk["run"].log.assert_not_called()


def test_notes_reject_credential_content_before_update(
    sdk: dict[str, Mock], tracking_config: forge.ForgeConfig
) -> None:
    sdk["api"].api_key = "unit-test-credential-value"
    with pytest.raises(ValueError, match="Credentials"):
        forge.update_stage_notes(
            tracking_config, "existing-run", "Do not upload unit-test-credential-value"
        )
    sdk["api"].run.assert_not_called()


def test_direct_config_construction_cannot_redirect_credentials() -> None:
    with pytest.raises(ValueError, match="verified"):
        forge.ForgeConfig(True, "https://not-forge.invalid", "owner", "project")


def test_training_artifacts_are_separate_from_evaluation_and_sanitized(
    sdk: dict[str, Mock], tracking_config: forge.ForgeConfig, tmp_path: Path
) -> None:
    tracker = forge.ForgeRun(
        tracking_config,
        stage="E1",
        algorithm="SFT",
        job_type="train",
        dataset="gsm8k-train16",
        run_id=None,
        run_config={"training_seed": 42},
        output_dir=tmp_path,
    )
    summary = {
        "status": "completed",
        "optimizer_steps": 2,
        "input_tokens_forward": 80,
        "supervised_tokens_forward": 40,
        "completed_compute_seconds": 0.5,
        "elapsed_seconds": 1.0,
        "provisional": True,
        "cost_incomplete": False,
        "run_directory": "/private/local/should-not-upload",
    }
    captured = {}

    def add_file(path: str, *, name: str) -> None:
        if name == "training.json":
            captured.update(json.loads(Path(path).read_text()))

    sdk["artifact"].add_file.side_effect = add_file
    local = tmp_path / "metrics.jsonl"
    local.write_text('{"train/optimizer_step": 2}\n')
    tracker.finish_training(summary, {"metrics.jsonl": local})
    assert "run_directory" not in captured
    assert captured["optimizer_steps"] == 2
    metrics = sdk["run"].summary.update.call_args.args[0]
    assert not any(key.startswith("eval/") for key in metrics)
    sdk["run"].log_artifact.return_value.wait.assert_called_once()
    sdk["run"].finish.assert_called_once_with(exit_code=0)


@pytest.mark.parametrize("include_validation_loss", [False, True])
def test_overview_exports_validation_metrics_without_inventing_missing_values(
    source: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    include_validation_loss: bool,
) -> None:
    import csv
    import sys

    from scripts import make_report

    if include_validation_loss:
        summary = json.loads(source.read_text())
        summary["validation_loss"] = {
            "loss": 0.3,
            "perplexity": 1.35,
            "mean_token_accuracy": 0.9,
        }
        source.write_text(json.dumps(summary))
    record = load_evaluation_record(source)
    report_root = tmp_path / "reports"
    record_local_stage(
        record,
        report_root=report_root,
        stage="E1",
        algorithm="SFT",
        run_id="test-eval",
        run_name="test",
        forge_url="unit-test-url",
        project_root=tmp_path,
    )
    output = tmp_path / "export"
    monkeypatch.setattr(make_report, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "make_report.py",
            "--report-root",
            str(report_root),
            "--output-dir",
            str(output),
        ],
    )
    make_report.main()
    result = json.loads((output / "experiments.json").read_text())[0]
    assert result["validation_loss"] == (0.3 if include_validation_loss else None)
    with (output / "experiments.csv").open(encoding="utf-8-sig") as stream:
        row = next(csv.DictReader(stream))
    assert row["validation_loss"] == ("0.3" if include_validation_loss else "")
