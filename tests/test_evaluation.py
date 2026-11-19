import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from eval import gsm8k
from monitor import forge
from rewards.verifier import VerificationResult
from scripts import evaluate


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


@pytest.fixture
def bundle(tmp_path: Path) -> dict[str, object]:
    rows = [
        {
            "id": f"gsm8k-train-{index:05d}",
            "source_index": index,
            "question": f"Question {index} continued",
            "answer": "Reference reasoning.\n#### 5",
        }
        for index in range(1, 4)
    ]
    directory = tmp_path / "artifacts"
    directory.mkdir()
    validation_path = directory / "validation.jsonl"
    validation_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    manifest = {
        "mode": "full",
        "artifact_directory": "../artifacts",
        "source": {
            "dataset_id": "openai/gsm8k",
            "dataset_config": "main",
            "revision": "a" * 40,
            "file": "main/train-00000-of-00001.parquet",
            "sha256": "c" * 64,
            "rows": 4,
        },
        "counts": {"train": 1, "validation": 3},
        "splits": {
            "train": {"file": "train.jsonl", "source_ids": ["gsm8k-train-00000"]},
            "validation": {
                "file": "validation.jsonl",
                "sha256": hashlib.sha256(validation_path.read_bytes()).hexdigest(),
                "source_ids": [row["id"] for row in rows],
            },
        },
    }
    manifest_path = tmp_path / "data" / "manifest.json"
    write_json(manifest_path, manifest)
    model_dir = tmp_path / "initial"
    model_dir.mkdir()
    model_manifest = {
        "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
        "revision": "b" * 40,
        "local_path": str(model_dir),
    }
    write_json(tmp_path / "data" / "initial_model.json", model_manifest)
    review_path = tmp_path / "cases" / "cases.json"
    write_json(
        review_path,
        {
            "cases": [
                {"id": str(index), "manually_checked": index < 20}
                for index in range(30)
            ]
        },
    )
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    (config_dir / "verifier.yaml").write_text(
        'absolute_tolerance: "0.000001"\n', encoding="utf-8"
    )
    config_path = config_dir / "evaluation.yaml"
    raw_config = {
        "data_manifest": "../data/manifest.json",
        "model_manifest": "../data/initial_model.json",
        "verifier_config": "verifier.yaml",
        "review_cases": "../cases/cases.json",
        "seed": 42,
        "max_new_tokens": 16,
        "prompt_template": "{question}\nReason step by step; put the final answer in \\boxed{}.",
    }
    config_path.write_text(yaml.safe_dump(raw_config), encoding="utf-8")
    return {
        "rows": rows,
        "manifest": manifest,
        "manifest_path": manifest_path,
        "validation_path": validation_path,
        "model_manifest": model_manifest,
        "review_path": review_path,
        "config_path": config_path,
        "raw_config": raw_config,
        "output_root": tmp_path / "runs",
    }


@pytest.fixture
def engine(
    bundle: dict[str, object],
    loaders: tuple[Mock, Mock],
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, Mock]:
    load = Mock(
        return_value=(
            bundle["model_manifest"],
            loaders[0].return_value,
            loaders[1].return_value,
        )
    )
    generate = Mock(
        return_value={
            "generated_text": r"\boxed{5}",
            "generated_tokens": 4,
            "prompt_tokens": 10,
            "generation_seconds": 0.5,
            "ended_with_eos": True,
            "truncated": False,
        }
    )
    verify = Mock(return_value=VerificationResult(1, "correct", "5", "5"))
    monkeypatch.setattr(gsm8k, "load_initial", load)
    monkeypatch.setattr(gsm8k, "generate_once", generate)
    monkeypatch.setattr(gsm8k, "verify_response", verify)
    return {"load": load, "generate": generate, "verify": verify}


def load_config(bundle: dict[str, object]) -> gsm8k.EvaluationConfig:
    return gsm8k.load_evaluation_config(bundle["config_path"])


def read_summary(root: Path) -> dict[str, object]:
    paths = list(root.glob("gsm8k-validation-*/*.json"))
    assert len(paths) == 1
    return json.loads(paths[0].read_text(encoding="utf-8"))


def read_samples(summary: dict[str, object]) -> list[dict[str, object]]:
    path = Path(summary["run_directory"]) / summary["samples_file"]
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def test_config_paths_are_relative_to_config_and_template_preserves_latex(
    bundle: dict[str, object],
) -> None:
    config = load_config(bundle)
    assert config.data_manifest == bundle["manifest_path"]
    assert config.review_cases == bundle["review_path"]
    rendered = gsm8k.render_prompt(config.prompt_template, "Use {x} as a symbol")
    assert "Use {x} as a symbol" in rendered
    assert r"\boxed{}" in rendered
    assert "{question}" not in rendered


@pytest.mark.parametrize(
    "template", ["No question placeholder", "{question} and {question}"]
)
def test_invalid_template_is_rejected(template: str, bundle: dict[str, object]) -> None:
    raw = bundle["raw_config"]
    raw["prompt_template"] = template
    bundle["config_path"].write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="exactly one"):
        load_config(bundle)


def test_validation_loader_reads_only_validation_and_preserves_unicode(
    bundle: dict[str, object],
) -> None:
    manifest, rows = gsm8k.load_validation(bundle["manifest_path"])
    assert rows == bundle["rows"]
    assert " " in rows[0]["question"]
    assert manifest["counts"]["validation"] == 3
    assert not (bundle["validation_path"].parent / "train.jsonl").exists()


def test_validation_hash_is_checked_before_parsing(bundle: dict[str, object]) -> None:
    bundle["validation_path"].write_text("not JSON", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        gsm8k.load_validation(bundle["manifest_path"])


@pytest.mark.parametrize(
    "change",
    [
        "smoke",
        "test_source",
        "floating_revision",
        "test_file",
        "membership",
        "overlap",
        "count",
    ],
)
def test_validation_rejects_wrong_source_or_membership(
    change: str, bundle: dict[str, object]
) -> None:
    manifest = bundle["manifest"]
    if change == "smoke":
        manifest["mode"] = "smoke"
    elif change == "test_source":
        manifest["source"]["file"] = "main/test-00000-of-00001.parquet"
    elif change == "floating_revision":
        manifest["source"]["revision"] = "main"
    elif change == "test_file":
        manifest["splits"]["validation"]["file"] = "test.jsonl"
    elif change == "membership":
        manifest["splits"]["validation"]["source_ids"].reverse()
    elif change == "overlap":
        manifest["splits"]["train"]["source_ids"] = ["gsm8k-train-00001"]
    else:
        manifest["counts"]["validation"] = 2
    write_json(bundle["manifest_path"], manifest)
    with pytest.raises(ValueError):
        gsm8k.load_validation(bundle["manifest_path"])


@pytest.mark.parametrize("limit", [0, -1, 4, 1.5, True])
def test_invalid_limit_fails_before_gpu_loading(
    limit: int, bundle: dict[str, object], engine: dict[str, Mock]
) -> None:
    with pytest.raises(ValueError, match="limit must"):
        gsm8k.evaluate_validation(
            load_config(bundle), bundle["output_root"], limit=limit
        )
    engine["load"].assert_not_called()
    assert not bundle["output_root"].exists()


@pytest.mark.parametrize("limit", [None, 3])
def test_full_validation_requires_manual_review_before_gpu_loading(
    limit: int | None, bundle: dict[str, object], engine: dict[str, Mock]
) -> None:
    write_json(
        bundle["review_path"], {"cases": [{"id": "pending", "manually_checked": False}]}
    )
    with pytest.raises(ValueError, match="20 manually checked"):
        gsm8k.evaluate_validation(
            load_config(bundle), bundle["output_root"], limit=limit
        )
    engine["load"].assert_not_called()
    assert not bundle["output_root"].exists()


def test_subset_is_explicitly_provisional_without_manual_review(
    bundle: dict[str, object], engine: dict[str, Mock]
) -> None:
    write_json(
        bundle["review_path"], {"cases": [{"id": "pending", "manually_checked": False}]}
    )
    summary = gsm8k.evaluate_validation(
        load_config(bundle), bundle["output_root"], limit=1
    )
    assert summary["mode"] == "validation_subset"
    assert summary["provisional"] is True
    assert summary["manual_review_count"] == 0
    assert summary["completed_examples"] == 1
    assert summary["validation_total"] == 3
    engine["load"].assert_called_once()
    assert len(read_samples(summary)) == 1


def test_full_run_aggregates_all_outcomes_tokens_and_fingerprints(
    bundle: dict[str, object], engine: dict[str, Mock]
) -> None:
    engine["verify"].side_effect = [
        VerificationResult(1, "correct", "5", "5"),
        VerificationResult(0, "incorrect", "4", "5"),
        VerificationResult(0, "truncated"),
    ]
    normal = engine["generate"].return_value
    engine["generate"].side_effect = [
        dict(normal),
        dict(normal),
        {**normal, "truncated": True},
    ]

    summary = gsm8k.evaluate_validation(load_config(bundle), bundle["output_root"])

    assert summary["mode"] == "validation"
    assert summary["status"] == "completed"
    assert summary["provisional"] is False
    assert summary["manual_review_count"] == 20
    assert summary["parameters"] == 6
    assert summary["evaluation_parameters"] == {
        "seed": 42,
        "max_new_tokens": 16,
        "prompt_template": load_config(bundle).prompt_template,
        "absolute_tolerance": "1/1000000",
        "do_sample": False,
    }
    assert summary["completed_examples"] == 3
    assert summary["greedy_accuracy"] == pytest.approx(1 / 3)
    assert summary["outcome_counts"] == {
        "correct": 1,
        "incorrect": 1,
        "truncated": 1,
        "format_failure": 0,
        "parse_failure": 0,
    }
    assert summary["generated_tokens_total"] == 12
    assert summary["generation_seconds_total"] == 1.5
    assert summary["mean_generated_tokens"] == 4
    assert summary["cost_incomplete"] is False
    assert summary["revision"] == "b" * 40
    assert all(len(value) == 64 for value in summary["fingerprints"].values())
    engine["load"].assert_called_once()
    assert engine["generate"].call_count == 3
    assert engine["verify"].call_args_list[-1].kwargs["truncated"] is True
    assert len(read_samples(summary)) == 3
    assert read_summary(bundle["output_root"])["status"] == "completed"


def test_runs_use_new_directories_and_limit_changes_parameter_fingerprint(
    bundle: dict[str, object], engine: dict[str, Mock]
) -> None:
    first = gsm8k.evaluate_validation(
        load_config(bundle), bundle["output_root"], limit=1
    )
    second = gsm8k.evaluate_validation(
        load_config(bundle), bundle["output_root"], limit=2
    )
    assert first["run_directory"] != second["run_directory"]
    assert (
        first["fingerprints"]["protocol_parameters"]
        != second["fingerprints"]["protocol_parameters"]
    )
    assert len(list(bundle["output_root"].glob("gsm8k-validation-*"))) == 2
    assert engine["load"].call_count == 2


def test_verification_failure_keeps_returned_generation_cost_and_sample(
    bundle: dict[str, object], engine: dict[str, Mock]
) -> None:
    engine["verify"].side_effect = ValueError("bad reference")
    with pytest.raises(ValueError, match="bad reference"):
        gsm8k.evaluate_validation(load_config(bundle), bundle["output_root"])
    summary = read_summary(bundle["output_root"])
    assert summary["status"] == "failed"
    assert summary["failed_stage"] == "verification"
    assert summary["completed_examples"] == 0
    assert summary["successful_generations"] == 1
    assert summary["generated_tokens_total"] == 4
    assert summary["generation_seconds_total"] == 0.5
    assert summary["cost_incomplete"] is False
    assert summary["greedy_accuracy"] is None
    sample = read_samples(summary)[0]
    assert sample["status"] == "verification_failed"
    assert sample["generation"]["generated_tokens"] == 4


def test_failed_generation_cost_is_unknown_not_fabricated_zero(
    bundle: dict[str, object], engine: dict[str, Mock]
) -> None:
    engine["generate"].side_effect = [
        engine["generate"].return_value,
        RuntimeError("generation failed"),
    ]
    with pytest.raises(RuntimeError, match="generation failed"):
        gsm8k.evaluate_validation(load_config(bundle), bundle["output_root"])
    summary = read_summary(bundle["output_root"])
    assert summary["failed_stage"] == "generation"
    assert summary["attempted_generations"] == 2
    assert summary["successful_generations"] == 1
    assert summary["generated_tokens_total"] is None
    assert summary["generation_seconds_total"] is None
    assert summary["known_generated_tokens_total"] == 4
    assert summary["known_generation_seconds_total"] == 0.5
    assert summary["unknown_generation_cost_calls"] == 1
    assert summary["cost_incomplete"] is True
    assert summary["completed_examples"] == 1
    assert len(read_samples(summary)) == 1


def test_model_loading_failure_is_recorded_without_generation_attempts(
    bundle: dict[str, object], engine: dict[str, Mock]
) -> None:
    engine["load"].side_effect = RuntimeError("model load failed")
    with pytest.raises(RuntimeError, match="model load failed"):
        gsm8k.evaluate_validation(load_config(bundle), bundle["output_root"])
    summary = read_summary(bundle["output_root"])
    assert summary["failed_stage"] == "model_load"
    assert summary["attempted_generations"] == 0
    assert summary["generated_tokens_total"] == 0
    assert summary["unknown_generation_cost_calls"] == 0
    engine["generate"].assert_not_called()


def test_cli_forwards_config_limit_and_output_without_loading_model(
    bundle: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    call = Mock(return_value={"status": "completed"})
    monkeypatch.setattr(evaluate, "evaluate_validation", call)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate.py",
            "--config",
            str(bundle["config_path"]),
            "--limit",
            "1",
            "--output-dir",
            str(bundle["output_root"]),
        ],
    )
    evaluate.main()
    call.assert_called_once_with(load_config(bundle), bundle["output_root"], limit=1)


def test_cli_cannot_select_test_split(monkeypatch: pytest.MonkeyPatch) -> None:
    call = Mock()
    monkeypatch.setattr(evaluate, "evaluate_validation", call)
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--split", "test"])
    with pytest.raises(SystemExit) as exc:
        evaluate.main()
    assert exc.value.code == 2
    call.assert_not_called()


def tracking_config_path(bundle: dict[str, object]) -> Path:
    path = bundle["config_path"].parent / "forge.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "enabled": True,
                "base_url": forge.FORGE_API,
                "entity": "test-entity",
                "project": "test-project",
            }
        ),
        encoding="utf-8",
    )
    raw = bundle["raw_config"]
    raw.update(
        tracking_config="forge.yaml",
        report_root="../reports",
        stage="E1",
        algorithm="SFT",
    )
    bundle["config_path"].write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def test_live_tracking_logs_each_sample_and_registers_its_source(
    bundle: dict[str, object], engine: dict[str, Mock], monkeypatch: pytest.MonkeyPatch
) -> None:
    tracking_config_path(bundle)
    tracker = Mock()
    tracker.run = Mock(id="live-test-run")
    tracker.name = "E1-SFT-eval-gsm8k-val3-es42"
    tracker.url = "live-test-run-url"
    start = Mock(return_value=tracker)
    monkeypatch.setattr(forge, "ForgeRun", start)

    summary = gsm8k.evaluate_validation(load_config(bundle), bundle["output_root"])

    assert summary["forge_run_id"] == "live-test-run"
    assert summary["forge_run_url"] == "live-test-run-url"
    assert summary["tracking_enabled"] is True
    assert summary["tracking_setup_seconds"] >= 0
    assert start.call_args.kwargs["stage"] == "E1"
    assert start.call_args.kwargs["algorithm"] == "SFT"
    assert tracker.log_evaluation.call_count == 3
    assert [call.kwargs["step"] for call in tracker.log_evaluation.call_args_list] == [
        1,
        2,
        3,
    ]
    tracker.finish.assert_called_once()
    assert tracker.finish.call_args.args[0]["status"] == "completed"
    assert tracker.finish.call_args.args[2]["examples"] == 3
    local_record = (
        bundle["config_path"].parent.parent / "reports" / "runs" / "live-test-run.yaml"
    )
    assert local_record.is_file()
    registered = yaml.safe_load(local_record.read_text(encoding="utf-8"))
    assert registered["forge_url"] == "live-test-run-url"
    assert registered["algorithm"] == "SFT"
    assert registered["provisional"] is False


def test_tracking_setup_error_stops_before_model_loading_and_is_recorded(
    bundle: dict[str, object], engine: dict[str, Mock], monkeypatch: pytest.MonkeyPatch
) -> None:
    tracking_config_path(bundle)
    monkeypatch.setattr(
        forge, "ForgeRun", Mock(side_effect=RuntimeError("tracking unavailable"))
    )

    with pytest.raises(RuntimeError, match="tracking unavailable"):
        gsm8k.evaluate_validation(load_config(bundle), bundle["output_root"], limit=1)

    engine["load"].assert_not_called()
    summary = read_summary(bundle["output_root"])
    assert summary["status"] == "failed"
    assert summary["failed_stage"] == "tracking_setup"
    assert summary["attempted_generations"] == 0
