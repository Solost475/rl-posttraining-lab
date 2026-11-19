import argparse
import hashlib
import json
import os
import random
import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import mkdtemp
from typing import Any

import pyarrow.parquet as pq
import yaml
from huggingface_hub import hf_hub_download

PROJECT_ROOT = Path(__file__).resolve().parents[1]
Example = dict[str, str | int]


@dataclass(frozen=True)
class DataConfig:
    dataset_id: str
    dataset_config: str
    revision: str
    train_file: str
    seed: int
    validation_size: int
    ngram_size: int
    near_duplicate_threshold: float
    smoke_examples: int
    smoke_validation_size: int

    def __post_init__(self) -> None:
        # 不允许通过配置误选 test，也不允许用会漂移的 main 代替 commit。
        if self.dataset_id != "openai/gsm8k" or self.dataset_config != "main":
            raise ValueError("Only the GSM8K main configuration is supported")
        if not re.fullmatch(r"main/train-\d{5}-of-\d{5}\.parquet", self.train_file):
            raise ValueError("Only a main training parquet file may be accessed")
        if not re.fullmatch(r"[0-9a-f]{40}", self.revision):
            raise ValueError("Dataset revision must be an exact 40-character commit")
        if self.validation_size < 1 or self.smoke_validation_size < 1:
            raise ValueError("Validation sizes must be positive")
        if self.smoke_examples <= self.smoke_validation_size:
            raise ValueError(
                "Smoke data must contain both training and validation rows"
            )
        if self.ngram_size < 1 or not 0 < self.near_duplicate_threshold <= 1:
            raise ValueError("Invalid n-gram size or similarity threshold")


@dataclass
class PreparedData:
    train: list[Example]
    validation: list[Example]
    dedup_report: dict[str, Any]


def load_config(path: Path) -> DataConfig:
    return DataConfig(**yaml.safe_load(path.read_text(encoding="utf-8")))


def question_key(question: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", question).casefold().split())


def word_ngrams(question: str, size: int) -> set[tuple[str, ...]]:
    words = question_key(question).split()
    return {
        tuple(words[index : index + size]) for index in range(len(words) - size + 1)
    }


def prepare_records(
    rows: Sequence[Mapping[str, object]],
    *,
    seed: int,
    validation_size: int,
    ngram_size: int,
    near_duplicate_threshold: float,
) -> PreparedData:
    """先去精确重复再固定验证集，只从训练侧删除跨集合近重复。"""
    if validation_size < 1 or ngram_size < 1:
        raise ValueError("Validation size and n-gram size must be positive")
    if not 0 < near_duplicate_threshold <= 1:
        raise ValueError("Similarity threshold must be in (0, 1]")

    unique: list[Example] = []
    seen: dict[str, Example] = {}
    exact_duplicates = []
    for index, row in enumerate(rows):
        question, answer = row.get("question"), row.get("answer")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"Invalid question at source row {index}")
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError(f"Invalid reference solution at source row {index}")
        example: Example = {
            "id": f"gsm8k-train-{index:05d}",
            "source_index": index,
            "question": question,
            "answer": answer,
        }
        key = question_key(question)
        if key in seen:
            exact_duplicates.append(
                {
                    "dropped_id": example["id"],
                    "kept_id": seen[key]["id"],
                    "reference_differs": answer != seen[key]["answer"],
                }
            )
        else:
            seen[key] = example
            unique.append(example)
    if len(unique) <= validation_size:
        raise ValueError("Not enough unique questions for both dataset splits")

    indices = list(range(len(unique)))
    random.Random(seed).shuffle(indices)
    validation_indices = set(indices[:validation_size])
    validation = [
        row for index, row in enumerate(unique) if index in validation_indices
    ]
    candidates = [
        row for index, row in enumerate(unique) if index not in validation_indices
    ]

    validation_grams = [
        word_ngrams(str(row["question"]), ngram_size) for row in validation
    ]
    inverted: dict[tuple[str, ...], set[int]] = {}
    for index, grams in enumerate(validation_grams):
        for gram in grams:
            inverted.setdefault(gram, set()).add(index)

    train = []
    near_duplicates = []
    for row in candidates:
        grams = word_ngrams(str(row["question"]), ngram_size)
        possible = set()
        for gram in grams:
            possible.update(inverted.get(gram, set()))
        best_index, best_score = None, 0.0
        # 固定候选顺序，避免相同相似度的匹配随集合遍历顺序变化。
        for index in sorted(possible):
            other = validation_grams[index]
            score = len(grams & other) / len(grams | other)
            if score > best_score:
                best_index, best_score = index, score
        if best_index is not None and best_score >= near_duplicate_threshold:
            near_duplicates.append(
                {
                    "dropped_train_id": row["id"],
                    "validation_id": validation[best_index]["id"],
                    "similarity": best_score,
                }
            )
        else:
            train.append(row)
    if not train:
        raise ValueError("Deduplication removed every training question")

    report = {
        "normalization": "NFKC_casefold_whitespace_v1",
        "exact_policy": "keep_first_source_row",
        "ngram_tokenization": "whitespace_words",
        "near_similarity": "set_jaccard",
        "ngram_size": ngram_size,
        "near_duplicate_threshold": near_duplicate_threshold,
        "exact_duplicates": exact_duplicates,
        "removed_train_validation_near_duplicates": near_duplicates,
        "counts": {
            "input": len(rows),
            "exact_duplicates_removed": len(exact_duplicates),
            "near_duplicates_removed": len(near_duplicates),
            "train": len(train),
            "validation": len(validation),
        },
        # test 仍封存，不能把未执行的 train/test 去重写成已通过。
        "test_comparison": "not_performed_test_sealed",
    }
    return PreparedData(train=train, validation=validation, dedup_report=report)


def download_training_file(config: DataConfig, cache_root: Path) -> Path:
    cache_root.mkdir(parents=True, exist_ok=True)
    download_dir = Path(mkdtemp(prefix="gsm8k-train-", dir=cache_root))
    # 精确下载单个 train 文件；整库准备可能连带获取 test，故不用整库接口。
    return Path(
        hf_hub_download(
            repo_id=config.dataset_id,
            repo_type="dataset",
            filename=config.train_file,
            revision=config.revision,
            local_dir=download_dir,
        )
    )


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _write_json(path: Path, value: object) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")


def _write_jsonl(path: Path, rows: list[Example]) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_prepared_data(
    prepared: PreparedData,
    *,
    config: DataConfig,
    source_file: Path,
    source_row_count: int,
    dataset_dir: Path,
    manifest_path: Path,
    smoke: bool,
) -> dict[str, Any]:
    dedup_path = manifest_path.with_name(f"{manifest_path.stem}.dedup.json")
    if manifest_path.exists() or dedup_path.exists() or dataset_dir.exists():
        raise FileExistsError("Prepared data already exists; reuse its frozen manifest")
    dataset_dir.mkdir(parents=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    _write_jsonl(dataset_dir / "train.jsonl", prepared.train)
    _write_jsonl(dataset_dir / "validation.jsonl", prepared.validation)
    _write_json(dedup_path, prepared.dedup_report)

    manifest = {
        "schema_version": 1,
        "mode": "smoke" if smoke else "full",
        "source": {
            "dataset_id": config.dataset_id,
            "dataset_config": config.dataset_config,
            "revision": config.revision,
            "file": config.train_file,
            "sha256": sha256_file(source_file),
            "rows": source_row_count,
        },
        "config": asdict(config),
        "artifact_directory": os.path.relpath(dataset_dir, manifest_path.parent),
        "counts": prepared.dedup_report["counts"],
        "splits": {
            name: {
                "file": f"{name}.jsonl",
                "sha256": sha256_file(dataset_dir / f"{name}.jsonl"),
                "source_ids": [row["id"] for row in rows],
            }
            for name, rows in (
                ("train", prepared.train),
                ("validation", prepared.validation),
            )
        },
        "dedup_report": {"file": dedup_path.name, "sha256": sha256_file(dedup_path)},
        "test_split_accessed": False,
    }
    # 不写时间戳，使同一输入与设置的划分文件及 manifest 可逐字节复现。
    _write_json(manifest_path, manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare train-only GSM8K splits and manifests."
    )
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "configs" / "gsm8k.yaml"
    )
    parser.add_argument(
        "--output-root", type=Path, default=PROJECT_ROOT / "data" / "processed"
    )
    parser.add_argument(
        "--manifest-root", type=Path, default=PROJECT_ROOT / "data" / "manifests"
    )
    parser.add_argument(
        "--cache-root",
        type=Path,
        default=Path.home() / ".cache" / "rl-posttraining-lab" / "datasets",
    )
    parser.add_argument(
        "--smoke", action="store_true", help="Use a small train-only prefix."
    )
    args = parser.parse_args()
    config = load_config(args.config.expanduser().resolve())
    tag = f"gsm8k-{config.revision[:12]}-seed{config.seed}" + (
        "-smoke" if args.smoke else ""
    )
    dataset_dir = args.output_root.expanduser().resolve() / tag
    manifest_path = args.manifest_root.expanduser().resolve() / f"{tag}.json"
    dedup_path = manifest_path.with_name(f"{tag}.dedup.json")
    if dataset_dir.exists() or manifest_path.exists() or dedup_path.exists():
        parser.error("Prepared data already exists; reuse the recorded manifest")

    source_file = download_training_file(config, args.cache_root.expanduser().resolve())
    rows = pq.read_table(source_file, columns=["question", "answer"]).to_pylist()
    source_row_count = len(rows)
    if args.smoke:
        rows = rows[: config.smoke_examples]
    prepared = prepare_records(
        rows,
        seed=config.seed,
        validation_size=config.smoke_validation_size
        if args.smoke
        else config.validation_size,
        ngram_size=config.ngram_size,
        near_duplicate_threshold=config.near_duplicate_threshold,
    )
    manifest = write_prepared_data(
        prepared,
        config=config,
        source_file=source_file,
        source_row_count=source_row_count,
        dataset_dir=dataset_dir,
        manifest_path=manifest_path,
        smoke=args.smoke,
    )
    print(
        json.dumps(
            {
                "mode": manifest["mode"],
                "counts": manifest["counts"],
                "manifest": str(manifest_path),
                "dataset_directory": str(dataset_dir),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
