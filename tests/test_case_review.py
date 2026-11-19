"""人工合成配对记录，只验证导出基础设施，不冒充实验或人工分析。"""

import csv
import json
from collections import Counter
from pathlib import Path

import pytest
import yaml

from monitor.case_review import (
    ANNOTATION_FIELDS,
    GROUP_LABELS,
    build_pairs,
    export_review,
    load_registered_evaluation,
    load_review_config,
    select_review_sample,
    spreadsheet_safe,
)
from monitor.experiments import sha256_file


@pytest.fixture
def review_config(tmp_path: Path):
    transitions = [("correct", "incorrect")] * 115 + [("correct", "truncated")] * 2
    transitions += [("incorrect", "correct")] * 43 + [("format_failure", "correct")] * 3
    transitions += [("parse_failure", "correct")] + [("truncated", "correct")] * 4
    transitions += [("correct", "correct")] * 192 + [("incorrect", "incorrect")] * 140
    registry = tmp_path / "reports" / "runs"
    registry.mkdir(parents=True)
    for offset, run_id in enumerate(("reference", "current")):
        directory = tmp_path / run_id
        directory.mkdir()
        samples = []
        for index, transition in enumerate(transitions):
            outcome = transition[offset]
            # 同时覆盖CSV公式、引号、Unicode分隔符和HTML结束标签。
            question = (
                '=1+1, "synthetic"' + chr(0x2028) + "continued"
                if index == 0
                else f"Synthetic question {index}"
            )
            response = (
                '</script><img src=x onerror="bad()"> & ' + r"\boxed{5}"
                if index == 0
                else r"\boxed{5}"
            )
            samples.append(
                {
                    "id": f"question-{index:04d}",
                    "question": question,
                    "reference_solution": "Synthetic reasoning.\n#### 5",
                    "generation": {
                        "prompt": question + ": boxed",
                        "generated_text": response,
                        "generated_tokens": 10,
                        "generation_seconds": 0.1,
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
                        "extracted_answer": "5" if outcome == "correct" else None,
                    },
                }
            )
        (directory / "samples.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in samples),
            encoding="utf-8",
        )
        counts = Counter(row["verification"]["outcome"] for row in samples)
        summary = {
            "status": "completed",
            "mode": "validation",
            "provisional": False,
            "completed_examples": 500,
            "generated_tokens_total": 5000,
            "generation_seconds_total": 50.0,
            "elapsed_seconds": 55.0,
            "greedy_accuracy": counts["correct"] / 500,
            "outcome_counts": {
                name: counts[name]
                for name in (
                    "correct",
                    "incorrect",
                    "format_failure",
                    "parse_failure",
                    "truncated",
                )
            },
            "validation_sha256": "same-synthetic-members",
            "evaluation_parameters": {"seed": 42, "max_new_tokens": 512},
            "fingerprints": {
                "verifier_config": "a" * 64,
                "verifier_implementation": "b" * 64,
            },
        }
        path = directory / "summary.json"
        path.write_text(json.dumps(summary))
        entry = {
            "id": run_id,
            "job_type": "eval",
            "source": {
                "summary": str(path.relative_to(tmp_path)),
                "summary_sha256": sha256_file(path),
                "samples_sha256": sha256_file(directory / "samples.jsonl"),
            },
        }
        (registry / (run_id + ".yaml")).write_text(yaml.safe_dump(entry))
    config = tmp_path / "review.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "project_root": ".",
                "report_root": "reports",
                "reference_id": "reference",
                "current_id": "current",
                "seed": 42,
                "sample_sizes": {
                    "regressed": 20,
                    "improved": 12,
                    "stable_correct": 4,
                    "stable_incorrect": 4,
                },
            }
        )
    )
    return load_review_config(config)


def pair_records(config):
    return build_pairs(
        load_registered_evaluation(config, "reference"),
        load_registered_evaluation(config, "current"),
    )


def test_pairing_preserves_original_text_and_leaves_every_manual_field_blank(
    review_config,
) -> None:
    pairs = pair_records(review_config)
    assert Counter(row["group"] for row in pairs) == {
        "regressed": 117,
        "improved": 51,
        "stable_correct": 192,
        "stable_incorrect": 140,
    }
    assert pairs[0]["initial_line"] == pairs[0]["current_line"] == 1
    assert (
        chr(0x2028) in pairs[0]["question"]
        and "</script>" in pairs[0]["current_response"]
    )
    assert all(row[key] == "" for row in pairs for key in ANNOTATION_FIELDS)


def test_stratified_sampling_is_reproducible_and_covers_rare_changes(
    review_config,
) -> None:
    pairs = pair_records(review_config)
    selected, strata = select_review_sample(
        pairs, seed=42, sample_sizes=review_config.sample_sizes
    )
    reverse = list(reversed(pair_records(review_config)))
    again, _ = select_review_sample(
        reverse, seed=42, sample_sizes=review_config.sample_sizes
    )
    assert [row["id"] for row in selected] == [row["id"] for row in again]
    assert len({row["id"] for row in selected}) == 40
    assert Counter(row["group"] for row in selected) == review_config.sample_sizes
    rare = [
        row
        for row in pairs
        if row["group"] in {"regressed", "improved"}
        and row["sampling_stratum"].endswith("rare_transition")
    ]
    assert len(rare) == 10 and all(
        row["sampled"] and row["inclusion_probability"] == 1 for row in rare
    )
    numeric = next(
        row for row in strata if row["stratum"] == "regressed/numeric_transition"
    )
    assert numeric["selected"] == 18 and numeric[
        "inclusion_probability"
    ] == pytest.approx(18 / 115)


def test_sampling_caps_small_groups_without_duplicates(review_config) -> None:
    pairs = pair_records(review_config)[:1]
    selected, _ = select_review_sample(
        pairs, seed=42, sample_sizes={key: 100 for key in GROUP_LABELS}
    )
    assert len(selected) == 1


def test_protocol_mismatch_prevents_pairing(review_config) -> None:
    first = load_registered_evaluation(review_config, "reference")
    second = load_registered_evaluation(review_config, "current")
    second.summary["evaluation_parameters"]["seed"] = 43
    with pytest.raises(ValueError, match="unmatched"):
        build_pairs(first, second)


def test_pairing_rejects_different_question_text(review_config) -> None:
    first = load_registered_evaluation(review_config, "reference")
    second = load_registered_evaluation(review_config, "current")
    second.samples[0]["question"] = "inconsistent metadata"
    with pytest.raises(ValueError, match="question text"):
        build_pairs(first, second)


def test_registry_rejects_source_mutation(review_config) -> None:
    path = review_config.project_root / "current" / "summary.json"
    summary = json.loads(path.read_text())
    summary["elapsed_seconds"] = 56
    path.write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="source has changed"):
        load_registered_evaluation(review_config, "current")


@pytest.mark.parametrize(
    "value", ["=1+1", " +1", "-5", "@SUM(A1)", "\t=unsafe", "\r=unsafe"]
)
def test_csv_formulas_are_text_not_executable(value: str) -> None:
    assert spreadsheet_safe(value) == "'" + value


def test_export_counts_blank_annotations_csv_roundtrip_and_safe_embedded_data(
    review_config, tmp_path: Path
) -> None:
    output = export_review(review_config, tmp_path / "export")
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["sample_size"] == 40 and manifest["total_pairs"] == 500
    assert len(manifest["sample_ids"]) == 40
    for filename, expected in [
        ("review_sample.csv", 40),
        ("changed_pairs.csv", 168),
        ("all_pairs.csv", 500),
    ]:
        with (output / filename).open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == expected
        assert all(
            row[label] == "" for row in rows for label in ANNOTATION_FIELDS.values()
        )
    with (output / "all_pairs.csv").open(encoding="utf-8-sig", newline="") as stream:
        first = next(csv.DictReader(stream))
    assert first["题目"].startswith("'=1+1")
    page = (output / "review.html").read_text()
    embedded = page.split('<script id="review-data" type="application/json">', 1)[
        1
    ].split("</script>", 1)[0]
    data = json.loads(embedded)
    assert data["pairs"][0]["current_response"].startswith("</script>")
    assert "</script>" not in embedded and "<img" not in page
    assert ".innerHTML" not in page and "localStorage" not in page
    with (output / "all_pairs.jsonl").open() as stream:
        assert len([json.loads(line) for line in stream]) == 500


def test_regeneration_never_overwrites_filled_review(
    review_config, tmp_path: Path
) -> None:
    first = export_review(review_config, tmp_path / "exports")
    worksheet = first / "review_sample.csv"
    worksheet.write_text("owner annotation; preserve me")
    second = export_review(review_config, tmp_path / "exports")
    assert first != second and worksheet.read_text() == "owner annotation; preserve me"
    assert (
        json.loads((first / "manifest.json").read_text())["sample_ids"]
        == json.loads((second / "manifest.json").read_text())["sample_ids"]
    )
