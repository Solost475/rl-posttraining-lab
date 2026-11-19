import hashlib
import json
import random
import sys
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import Mock

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from data import prepare_gsm8k as preparation


@pytest.fixture
def config() -> preparation.DataConfig:
    return preparation.DataConfig(
        dataset_id="openai/gsm8k",
        dataset_config="main",
        revision="a" * 40,
        train_file="main/train-00000-of-00001.parquet",
        seed=42,
        validation_size=4,
        ngram_size=3,
        near_duplicate_threshold=0.9,
        smoke_examples=6,
        smoke_validation_size=2,
    )


@pytest.fixture
def rows() -> list[dict[str, str]]:
    return [
        {
            "question": f"Question number {index} has independent item {index}.",
            "answer": f"Reference reasoning.\n#### {index}",
        }
        for index in range(12)
    ]


def prepare(
    rows: list[dict[str, str]], config: preparation.DataConfig
) -> preparation.PreparedData:
    return preparation.prepare_records(
        rows,
        seed=config.seed,
        validation_size=config.validation_size,
        ngram_size=config.ngram_size,
        near_duplicate_threshold=config.near_duplicate_threshold,
    )


def test_split_is_reproducible_disjoint_and_preserves_references(
    rows: list[dict[str, str]], config: preparation.DataConfig
) -> None:
    result = prepare(rows, config)

    assert result == prepare(rows, config)
    assert len(result.validation) == 4
    assert len(result.train) == 8
    assert {row["id"] for row in result.train}.isdisjoint(
        row["id"] for row in result.validation
    )
    for row in result.train + result.validation:
        assert row["answer"] == rows[row["source_index"]]["answer"]
    assert result.dedup_report["test_comparison"] == "not_performed_test_sealed"


def test_question_normalization_is_explicit() -> None:
    assert preparation.question_key("  Ａ\n B  C? ") == "a b c?"


def test_exact_duplicates_keep_first_source_row(
    rows: list[dict[str, str]], config: preparation.DataConfig
) -> None:
    rows.append(
        {
            "question": "  " + rows[0]["question"].upper(),
            "answer": "Another solution.\n#### 0",
        }
    )

    result = prepare(rows, config)

    assert len(result.train) + len(result.validation) == 12
    assert all(row["source_index"] != 12 for row in result.train + result.validation)
    assert result.dedup_report["exact_duplicates"] == [
        {
            "dropped_id": "gsm8k-train-00012",
            "kept_id": "gsm8k-train-00000",
            "reference_differs": True,
        }
    ]


def test_near_duplicates_are_removed_only_from_training(
    rows: list[dict[str, str]], config: preparation.DataConfig
) -> None:
    order = list(range(len(rows)))
    random.Random(config.seed).shuffle(order)
    validation_index = order[0]
    near_index = order[1]
    rows[validation_index]["question"] = (
        "one two three four five six seven eight nine ten"
    )
    rows[near_index]["question"] = "one two three four five six seven eight nine eleven"
    settings = replace(
        config, validation_size=1, ngram_size=2, near_duplicate_threshold=0.8
    )

    result = prepare(rows, settings)

    assert result.validation[0]["source_index"] == validation_index
    assert all(row["source_index"] != near_index for row in result.train)
    dropped = result.dedup_report["removed_train_validation_near_duplicates"]
    assert len(dropped) == 1
    assert dropped[0]["similarity"] == 0.8
    assert dropped[0]["validation_id"] == result.validation[0]["id"]


def test_short_questions_do_not_create_empty_gram_matches(
    rows: list[dict[str, str]], config: preparation.DataConfig
) -> None:
    result = prepare(rows, replace(config, ngram_size=100))
    assert len(result.train) == 8
    assert result.dedup_report["counts"]["near_duplicates_removed"] == 0


@pytest.mark.parametrize(
    "field,value", [("question", ""), ("question", None), ("answer", "")]
)
def test_invalid_source_rows_are_rejected(
    field: str,
    value: object,
    rows: list[dict[str, str]],
    config: preparation.DataConfig,
) -> None:
    rows[0][field] = value
    with pytest.raises(ValueError, match="source row"):
        prepare(rows, config)


def test_insufficient_unique_data_is_rejected(config: preparation.DataConfig) -> None:
    rows = [{"question": "same question", "answer": "#### 1"}] * 6
    with pytest.raises(ValueError, match="Not enough unique"):
        prepare(rows, config)


@pytest.mark.parametrize(
    "change",
    [
        {"train_file": "main/test-00000-of-00001.parquet"},
        {"train_file": "../main/train-00000-of-00001.parquet"},
        {"dataset_config": "socratic"},
        {"dataset_id": "some/other-dataset"},
        {"revision": "main"},
    ],
)
def test_config_cannot_access_test_or_floating_revision(
    change: dict[str, object], config: preparation.DataConfig
) -> None:
    with pytest.raises(ValueError):
        replace(config, **change)


def test_download_selects_only_pinned_train_file_in_new_empty_directory(
    tmp_path: Path,
    config: preparation.DataConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    directories = []

    def download(**kwargs: object) -> str:
        assert kwargs["repo_id"] == "openai/gsm8k"
        assert kwargs["repo_type"] == "dataset"
        assert kwargs["filename"] == config.train_file
        assert kwargs["revision"] == config.revision
        directory = kwargs["local_dir"]
        assert directory.is_dir()
        assert not any(directory.iterdir())
        directories.append(directory)
        path = directory / config.train_file
        path.parent.mkdir()
        path.write_bytes(b"training parquet fixture")
        return str(path)

    monkeypatch.setattr(preparation, "hf_hub_download", download)
    first = preparation.download_training_file(config, tmp_path / "cache")
    second = preparation.download_training_file(config, tmp_path / "cache")

    assert first != second
    assert len(set(directories)) == 2


def test_output_hashes_membership_and_bytes_are_reproducible(
    tmp_path: Path, rows: list[dict[str, str]], config: preparation.DataConfig
) -> None:
    source_file = tmp_path / "source.parquet"
    source_file.write_bytes(b"source fixture")
    rows[0]["question"] += " question continuation"
    rows[0]["answer"] += "\u0085reference continuation"
    prepared = prepare(rows, config)
    manifests = []
    for name in ("first", "second"):
        root = tmp_path / name
        manifest_path = root / "manifests" / "dataset.json"
        dataset_dir = root / "processed" / "dataset"
        manifest = preparation.write_prepared_data(
            prepared,
            config=config,
            source_file=source_file,
            source_row_count=len(rows),
            dataset_dir=dataset_dir,
            manifest_path=manifest_path,
            smoke=False,
        )
        manifests.append(manifest_path)
        assert (
            manifest["source"]["sha256"]
            == hashlib.sha256(b"source fixture").hexdigest()
        )
        assert manifest["test_split_accessed"] is False
        for split in ("train", "validation"):
            path = dataset_dir / f"{split}.jsonl"
            assert manifest["splits"][split]["sha256"] == preparation.sha256_file(path)
            # Unicode 分隔符可出现在 JSON 字符串中，不能用 str.splitlines 分记录。
            with path.open(encoding="utf-8") as stream:
                written = [json.loads(line) for line in stream]
            assert written == (
                prepared.train if split == "train" else prepared.validation
            )
            assert manifest["splits"][split]["source_ids"] == [
                row["id"] for row in written
            ]
        with pytest.raises(FileExistsError, match="frozen manifest"):
            preparation.write_prepared_data(
                prepared,
                config=config,
                source_file=source_file,
                source_row_count=len(rows),
                dataset_dir=dataset_dir,
                manifest_path=manifest_path,
                smoke=False,
            )
    assert manifests[0].read_bytes() == manifests[1].read_bytes()


def test_cli_smoke_and_full_use_same_train_only_pipeline(
    tmp_path: Path,
    rows: list[dict[str, str]],
    config: preparation.DataConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(asdict(config)), encoding="utf-8")
    source_file = tmp_path / "train.parquet"
    pq.write_table(pa.Table.from_pylist(rows), source_file)
    download = Mock(return_value=source_file)
    monkeypatch.setattr(preparation, "download_training_file", download)
    manifest_root = tmp_path / "manifests"
    for smoke in (True, False):
        args = [
            "prepare_gsm8k.py",
            "--config",
            str(config_path),
            "--output-root",
            str(tmp_path / "processed"),
            "--manifest-root",
            str(manifest_root),
        ]
        if smoke:
            args.append("--smoke")
        monkeypatch.setattr(sys, "argv", args)
        preparation.main()

    manifests = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in manifest_root.glob("*.json")
        if not path.name.endswith(".dedup.json")
    ]
    by_mode = {manifest["mode"]: manifest for manifest in manifests}
    assert by_mode["smoke"]["counts"]["input"] == 6
    assert by_mode["smoke"]["counts"]["validation"] == 2
    assert by_mode["full"]["counts"]["input"] == 12
    assert by_mode["full"]["counts"]["validation"] == 4
    assert all(manifest["source"]["rows"] == 12 for manifest in manifests)
    assert download.call_count == 2
