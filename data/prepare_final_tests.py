"""准备并冻结 E6 最终盲测数据集（GSM8K test 1,319 题 + 跨域 MATH-500）。

安全约束：
1. 必须显式传入 ``--final`` 才允许下载或写入最终测试集，防止常规流程误触封存集。
2. 原始数据集只锁定 40 位精确 Git commit SHA，并写入带 SHA-256 校验的只读 manifest。
3. 保留官方测试集 100% 原始成员（不删题），同时对 GSM8K test 与训练/验证集执行精确及
   5-gram 近似重复审计并如实记录在 manifest 中。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import yaml
from huggingface_hub import hf_hub_download

from data.prepare_gsm8k import question_key, word_ngrams
from rewards.verifier import extract_reference_answer, normalize_answer

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def _validate_commit(revision: str) -> None:
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError(f"Dataset revision must be a 40-char commit SHA: {revision!r}")


def audit_overlap_against_split(
    test_rows: list[dict[str, Any]],
    reference_rows: list[dict[str, Any]],
    *,
    ngram_size: int = 5,
    threshold: float = 0.9,
) -> dict[str, Any]:
    """统计测试集与参考划分的精确重复及 n-gram Jaccard 近似重复，不修改测试集。"""
    ref_exact: dict[str, str] = {}
    ref_ngrams: list[tuple[str, set[tuple[str, ...]]]] = []
    for row in reference_rows:
        q = str(row["question"])
        ref_exact.setdefault(question_key(q), str(row["id"]))
        grams = word_ngrams(q, ngram_size)
        if grams:
            ref_ngrams.append((str(row["id"]), grams))

    exact_matches: list[dict[str, str]] = []
    near_matches: list[dict[str, Any]] = []
    for row in test_rows:
        tid = str(row["id"])
        q = str(row["question"])
        key = question_key(q)
        if key in ref_exact:
            exact_matches.append({"test_id": tid, "reference_id": ref_exact[key]})
            continue
        t_grams = word_ngrams(q, ngram_size)
        if not t_grams:
            continue
        best_sim = 0.0
        best_ref: str | None = None
        for rid, r_grams in ref_ngrams:
            inter = len(t_grams & r_grams)
            if inter == 0:
                continue
            union = len(t_grams) + len(r_grams) - inter
            sim = inter / union
            if sim > best_sim:
                best_sim = sim
                best_ref = rid
        if best_ref is not None and best_sim >= threshold:
            near_matches.append(
                {
                    "test_id": tid,
                    "reference_id": best_ref,
                    "jaccard": round(best_sim, 6),
                }
            )
    return {
        "exact_overlap_count": len(exact_matches),
        "near_overlap_count": len(near_matches),
        "ngram_size": ngram_size,
        "near_duplicate_threshold": threshold,
        "exact_matches": exact_matches,
        "near_matches": near_matches,
    }


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def prepare_gsm8k_test(
    cfg: dict[str, Any],
    *,
    config_dir: Path,
    output_root: Path,
    manifest_root: Path,
    cache_root: Path,
    allow_final: bool,
) -> Path:
    if not allow_final:
        raise PermissionError("Refusing to access sealed GSM8K test without --final")
    dataset_id = str(cfg["dataset_id"])
    revision = str(cfg["revision"])
    test_file = str(cfg["test_file"])
    expected_rows = int(cfg["expected_rows"])
    _validate_commit(revision)
    if dataset_id != "openai/gsm8k" or not re.fullmatch(
        r"main/test-\d{5}-of-\d{5}\.parquet", test_file
    ):
        raise ValueError("Invalid GSM8K test source configuration")

    tag = f"gsm8k-test-{revision[:12]}"
    dataset_dir = output_root / tag
    manifest_path = manifest_root / f"{tag}.json"
    if manifest_path.exists():
        print(f"Reusing existing GSM8K test manifest: {manifest_path}")
        return manifest_path
    if dataset_dir.exists():
        raise FileExistsError(f"Directory exists without manifest: {dataset_dir}")

    # 禁用 Xet 以沿用项目稳定的普通 HTTP 路径下载小体积数据文件。
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    source_path = Path(
        hf_hub_download(
            repo_id=dataset_id,
            repo_type="dataset",
            filename=test_file,
            revision=revision,
            cache_dir=str(cache_root),
        )
    )
    raw_rows = pq.read_table(source_path, columns=["question", "answer"]).to_pylist()
    if len(raw_rows) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} GSM8K test rows, got {len(raw_rows)}"
        )

    records: list[dict[str, Any]] = []
    for idx, row in enumerate(raw_rows):
        question, answer = row.get("question"), row.get("answer")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"Empty question at GSM8K test row {idx}")
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError(f"Empty answer at GSM8K test row {idx}")
        ref = extract_reference_answer(answer)
        if ref is None or normalize_answer(ref) is None:
            raise ValueError(
                f"Unparseable GSM8K reference answer at row {idx}: {ref!r}"
            )
        records.append(
            {
                "id": f"gsm8k-test-{idx:05d}",
                "source_index": idx,
                "question": question,
                "answer": answer,
            }
        )

    # 审计官方测试集与冻结 train/validation 之间是否存在精确或近似重复。
    tv_manifest_path = (config_dir / cfg["train_val_manifest"]).resolve()
    tv_manifest = json.loads(tv_manifest_path.read_text(encoding="utf-8"))
    tv_dir = (tv_manifest_path.parent / tv_manifest["artifact_directory"]).resolve()
    train_rows = _load_jsonl(tv_dir / tv_manifest["splits"]["train"]["file"])
    val_rows = _load_jsonl(tv_dir / tv_manifest["splits"]["validation"]["file"])
    ngram_size = int(cfg.get("ngram_size", 5))
    threshold = float(cfg.get("near_duplicate_threshold", 0.9))
    contamination_audit = {
        "train_val_manifest": os.path.relpath(tv_manifest_path, PROJECT_ROOT),
        "train_val_manifest_sha256": sha256_file(tv_manifest_path),
        "vs_train": audit_overlap_against_split(
            records, train_rows, ngram_size=ngram_size, threshold=threshold
        ),
        "vs_validation": audit_overlap_against_split(
            records, val_rows, ngram_size=ngram_size, threshold=threshold
        ),
        "policy": "audit_only_official_test_membership_preserved",
    }

    dataset_dir.mkdir(parents=True)
    manifest_root.mkdir(parents=True, exist_ok=True)
    out_file = dataset_dir / "test.jsonl"
    _write_jsonl(out_file, records)

    manifest = {
        "schema_version": 1,
        "benchmark": "gsm8k_test",
        "mode": "final_test",
        "sealed_until_final_flag": True,
        "source": {
            "dataset_id": dataset_id,
            "dataset_config": str(cfg["dataset_config"]),
            "revision": revision,
            "file": test_file,
            "sha256": sha256_file(source_path),
            "rows": len(raw_rows),
        },
        "artifact_directory": os.path.relpath(dataset_dir, manifest_path.parent),
        "counts": {"test": len(records)},
        "splits": {
            "test": {
                "file": "test.jsonl",
                "sha256": sha256_file(out_file),
                "source_ids": [r["id"] for r in records],
            }
        },
        "contamination_audit": contamination_audit,
    }
    _write_json(manifest_path, manifest)
    return manifest_path


def prepare_math500_test(
    cfg: dict[str, Any],
    *,
    output_root: Path,
    manifest_root: Path,
    cache_root: Path,
    allow_final: bool,
) -> Path:
    if not allow_final:
        raise PermissionError("Refusing to access sealed MATH-500 test without --final")
    dataset_id = str(cfg["dataset_id"])
    revision = str(cfg["revision"])
    test_file = str(cfg["test_file"])
    expected_rows = int(cfg["expected_rows"])
    _validate_commit(revision)
    if dataset_id != "HuggingFaceH4/MATH-500" or test_file != "test.jsonl":
        raise ValueError("Invalid MATH-500 test source configuration")

    tag = f"math500-test-{revision[:12]}"
    dataset_dir = output_root / tag
    manifest_path = manifest_root / f"{tag}.json"
    if manifest_path.exists():
        print(f"Reusing existing MATH-500 manifest: {manifest_path}")
        return manifest_path
    if dataset_dir.exists():
        raise FileExistsError(f"Directory exists without manifest: {dataset_dir}")

    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    source_path = Path(
        hf_hub_download(
            repo_id=dataset_id,
            repo_type="dataset",
            filename=test_file,
            revision=revision,
            cache_dir=str(cache_root),
        )
    )
    raw_rows = _load_jsonl(source_path)
    if len(raw_rows) != expected_rows:
        raise ValueError(f"Expected {expected_rows} MATH-500 rows, got {len(raw_rows)}")

    records: list[dict[str, Any]] = []
    level_counts: Counter[int] = Counter()
    subject_counts: Counter[str] = Counter()
    for idx, row in enumerate(raw_rows):
        problem = row.get("problem")
        answer = row.get("answer")
        solution = row.get("solution", "")
        subject = str(row.get("subject", "Unknown"))
        level = int(row.get("level", 0))
        unique_id = str(row.get("unique_id", f"math500-{idx:04d}"))
        if not isinstance(problem, str) or not problem.strip():
            raise ValueError(f"Empty problem at MATH-500 row {idx}")
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError(f"Empty answer at MATH-500 row {idx}")
        level_counts[level] += 1
        subject_counts[subject] += 1
        records.append(
            {
                "id": f"math500-test-{idx:04d}",
                "source_index": idx,
                "unique_id": unique_id,
                "question": problem,
                "answer": answer,
                "solution": str(solution),
                "subject": subject,
                "level": level,
            }
        )

    dataset_dir.mkdir(parents=True)
    manifest_root.mkdir(parents=True, exist_ok=True)
    out_file = dataset_dir / "test.jsonl"
    _write_jsonl(out_file, records)

    manifest = {
        "schema_version": 1,
        "benchmark": "math500_test",
        "mode": "final_test",
        "sealed_until_final_flag": True,
        "source": {
            "dataset_id": dataset_id,
            "revision": revision,
            "file": test_file,
            "sha256": sha256_file(source_path),
            "rows": len(raw_rows),
        },
        "artifact_directory": os.path.relpath(dataset_dir, manifest_path.parent),
        "counts": {
            "test": len(records),
            "by_level": {str(k): level_counts[k] for k in sorted(level_counts)},
            "by_subject": {k: subject_counts[k] for k in sorted(subject_counts)},
        },
        "splits": {
            "test": {
                "file": "test.jsonl",
                "sha256": sha256_file(out_file),
                "source_ids": [r["id"] for r in records],
            }
        },
    }
    _write_json(manifest_path, manifest)
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare sealed E6 final test datasets (GSM8K test + MATH-500)."
    )
    parser.add_argument(
        "--final",
        action="store_true",
        help="Explicit authorization required to unseal and prepare final test sets.",
    )
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "configs" / "final_tests.yaml"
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
    args = parser.parse_args()
    if not args.final:
        parser.error("Final test sets are sealed; pass --final explicitly to prepare.")

    cfg_path = args.config.expanduser().resolve()
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    out_root = args.output_root.expanduser().resolve()
    man_root = args.manifest_root.expanduser().resolve()
    cache_root = args.cache_root.expanduser().resolve()

    gsm_manifest = prepare_gsm8k_test(
        raw["gsm8k_test"],
        config_dir=cfg_path.parent,
        output_root=out_root,
        manifest_root=man_root,
        cache_root=cache_root,
        allow_final=args.final,
    )
    math_manifest = prepare_math500_test(
        raw["math500_test"],
        output_root=out_root,
        manifest_root=man_root,
        cache_root=cache_root,
        allow_final=args.final,
    )
    gsm_data = json.loads(gsm_manifest.read_text(encoding="utf-8"))
    math_data = json.loads(math_manifest.read_text(encoding="utf-8"))
    print(
        json.dumps(
            {
                "gsm8k_test": {
                    "manifest": str(gsm_manifest),
                    "rows": gsm_data["counts"]["test"],
                    "vs_train_exact": gsm_data["contamination_audit"]["vs_train"][
                        "exact_overlap_count"
                    ],
                    "vs_train_near": gsm_data["contamination_audit"]["vs_train"][
                        "near_overlap_count"
                    ],
                    "vs_val_exact": gsm_data["contamination_audit"]["vs_validation"][
                        "exact_overlap_count"
                    ],
                    "vs_val_near": gsm_data["contamination_audit"]["vs_validation"][
                        "near_overlap_count"
                    ],
                },
                "math500_test": {
                    "manifest": str(math_manifest),
                    "counts": math_data["counts"],
                },
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
