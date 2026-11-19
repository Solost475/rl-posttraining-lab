"""生成可追溯的配对复核材料；只配对与抽样，不代填人工结论或改分。"""

import csv
import json
import os
import random
import re
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import mkdtemp
from typing import Any

import yaml

from monitor.experiments import (
    EvaluationRecord,
    comparable_evaluations,
    load_evaluation_record,
    sha256_file,
)

GROUP_LABELS = {
    "regressed": "退步",
    "improved": "改善",
    "stable_correct": "稳定正确",
    "stable_incorrect": "稳定失败",
}
OUTCOME_LABELS = {
    "correct": "正确",
    "incorrect": "数值错误",
    "format_failure": "格式失败",
    "parse_failure": "解析失败",
    "truncated": "截断",
}
# 自动列与人工列分离；包括复核状态在内的所有人工列初始均为空。
ANNOTATION_FIELDS = {
    "key_equation": "人工_正确关键关系式",
    "first_error_quote": "人工_第一处问题原文",
    "error_model": "人工_问题所在模型",
    "primary_error_type": "人工_主错误类型",
    "initial_semantic_correctness": "人工_参照模型数值判断",
    "current_semantic_correctness": "人工_当前模型数值判断",
    "initial_reasoning_quality": "人工_参照模型推理质量",
    "current_reasoning_quality": "人工_当前模型推理质量",
    "protocol_only_change": "人工_是否仅协议变化",
    "confidence": "人工_置信度",
    "reviewer": "人工_复核人",
    "reviewed_at": "人工_复核日期",
    "review_status": "人工_复核状态",
    "notes": "人工_备注",
    "hypothesis_to_test": "人工_待验证假设",
}
CSV_FIELDS = {
    "id": "样本ID",
    "reference_model": "参照模型",
    "current_model": "当前模型",
    "group_label": "分组",
    "transition_label": "结果转移",
    "sampled": "是否试标集",
    "sample_order": "试标顺序",
    "sampling_stratum": "抽样层",
    "inclusion_probability": "抽中概率",
    "question": "题目",
    "reference_solution": "官方参考解",
    "reference_answer": "参考数值",
    "initial_response": "参照模型回答",
    "current_response": "当前模型回答",
    "initial_outcome": "参照模型评分类型",
    "current_outcome": "当前模型评分类型",
    "initial_reward": "参照模型奖励",
    "current_reward": "当前模型奖励",
    "initial_answer": "参照模型抽取值",
    "current_answer": "当前模型抽取值",
    "initial_tokens": "参照模型生成token",
    "current_tokens": "当前模型生成token",
    "initial_truncated": "参照模型截断",
    "current_truncated": "当前模型截断",
    "initial_line": "参照模型原始文件行号",
    "current_line": "当前模型原始文件行号",
    **ANNOTATION_FIELDS,
}


@dataclass(frozen=True)
class CaseReviewConfig:
    path: Path
    project_root: Path
    report_root: Path
    reference_id: str
    current_id: str
    seed: int
    sample_sizes: dict[str, int]


def load_review_config(path: Path) -> CaseReviewConfig:
    path = path.expanduser().resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if type(raw["seed"]) is not int or raw["seed"] < 0:
        raise ValueError("Review seed must be a nonnegative integer")
    sizes = raw["sample_sizes"]
    if (
        set(sizes) != set(GROUP_LABELS)
        or any(type(size) is not int or size < 0 for size in sizes.values())
        or not sum(sizes.values())
    ):
        raise ValueError("Specify nonnegative quotas for all four review groups")
    for key in ("reference_id", "current_id"):
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", raw[key]):
            raise ValueError("Invalid registered evaluation ID")
    return CaseReviewConfig(
        path,
        (path.parent / raw["project_root"]).resolve(),
        (path.parent / raw["report_root"]).resolve(),
        raw["reference_id"],
        raw["current_id"],
        raw["seed"],
        sizes,
    )


def load_registered_evaluation(
    config: CaseReviewConfig, run_id: str
) -> EvaluationRecord:
    entry = yaml.safe_load(
        (config.report_root / "runs" / f"{run_id}.yaml").read_text(encoding="utf-8")
    )
    if entry["id"] != run_id or entry.get("job_type") != "eval":
        raise ValueError("Expected an explicitly registered evaluation")
    source = entry["source"]
    record = load_evaluation_record(config.project_root / source["summary"])
    if (
        record.source_sha256 != source["summary_sha256"]
        or record.samples_sha256 != source["samples_sha256"]
    ):
        raise ValueError("Registered immutable evaluation source has changed")
    return record


def build_pairs(
    reference: EvaluationRecord, current: EvaluationRecord
) -> list[dict[str, Any]]:
    comparison = comparable_evaluations(reference, current)
    if not comparison["comparable"]:
        raise ValueError(
            f"Cannot review unmatched evaluations: {comparison['reasons']}"
        )
    second = {row["id"]: (line, row) for line, row in enumerate(current.samples, 1)}
    pairs = []
    for line, first in enumerate(reference.samples, 1):
        new_line, last = second[first["id"]]
        if first["question"] != last["question"]:
            raise ValueError("Paired question text differs")
        old_result, new_result = first["verification"], last["verification"]
        old_reward, new_reward = old_result["reward"], new_result["reward"]
        group = (
            "regressed"
            if old_reward > new_reward
            else "improved"
            if old_reward < new_reward
            else "stable_correct"
            if old_reward
            else "stable_incorrect"
        )
        pair = {
            "id": first["id"],
            "reference_model": reference.summary.get("algorithm", "Initial"),
            "current_model": current.summary.get("algorithm", "当前模型"),
            "group": group,
            "group_label": GROUP_LABELS[group],
            "transition": f"{old_result['outcome']}->{new_result['outcome']}",
            "transition_label": f"{OUTCOME_LABELS[old_result['outcome']]} → {OUTCOME_LABELS[new_result['outcome']]}",
            "question": first["question"],
            "reference_solution": first["reference_solution"],
            "reference_answer": old_result["reference_answer"],
            "initial_line": line,
            "current_line": new_line,
        }
        for prefix, sample in (("initial", first), ("current", last)):
            result, generation = sample["verification"], sample["generation"]
            pair.update(
                {
                    f"{prefix}_response": generation["generated_text"],
                    f"{prefix}_outcome": result["outcome"],
                    f"{prefix}_reward": result["reward"],
                    f"{prefix}_answer": result["extracted_answer"],
                    f"{prefix}_tokens": generation["generated_tokens"],
                    f"{prefix}_truncated": generation["truncated"],
                }
            )
        pair.update({key: "" for key in ANNOTATION_FIELDS})
        pairs.append(pair)
    return sorted(pairs, key=lambda row: row["id"])


def select_review_sample(
    pairs: list[dict[str, Any]], *, seed: int, sample_sizes: dict[str, int]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """先覆盖稀少协议/预算转移，再抽一般转移；控制组单纯随机，不看回答内容。"""
    rng = random.Random(seed)
    selected, strata = [], []
    for group in GROUP_LABELS:
        candidates = sorted(
            (row for row in pairs if row["group"] == group), key=lambda row: row["id"]
        )
        quota = min(sample_sizes[group], len(candidates))
        rare = [
            row
            for row in candidates
            if row["initial_outcome"] not in {"correct", "incorrect"}
            or row["current_outcome"] not in {"correct", "incorrect"}
        ]
        if group in {"regressed", "improved"}:
            strata_candidates = [
                ("rare_transition", rare, min(quota, len(rare))),
                (
                    "numeric_transition",
                    [row for row in candidates if row not in rare],
                    max(0, quota - len(rare)),
                ),
            ]
        else:
            strata_candidates = [("random_control", candidates, quota)]
        for kind, population, count in strata_candidates:
            chosen = rng.sample(population, count)
            ids = {row["id"] for row in chosen}
            probability = count / len(population) if population else 0.0
            stratum = group + "/" + kind
            strata.append(
                {
                    "stratum": stratum,
                    "population": len(population),
                    "selected": count,
                    "inclusion_probability": probability,
                }
            )
            for row in population:
                row.update(
                    sampled=row["id"] in ids,
                    sampling_stratum=stratum,
                    inclusion_probability=probability,
                    sample_order="",
                )
            selected.extend(chosen)
    # 顺序在抽样后固定；重新生成不会因为文件行顺序变化而换题。
    selected.sort(key=lambda row: (list(GROUP_LABELS).index(row["group"]), row["id"]))
    for index, row in enumerate(selected, 1):
        row["sample_order"] = index
    return selected, strata


def spreadsheet_safe(value: Any) -> Any:
    # CSV 可直接打开到表格软件：阻止模型/题目文本被解释为公式；JSONL保留原文。
    if isinstance(value, str) and value.lstrip().lstrip(
        chr(0xFEFF)
    ).lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def write_csv(path: Path, pairs: list[dict[str, Any]]) -> None:
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(CSV_FIELDS.values()))
        writer.writeheader()
        for pair in pairs:
            writer.writerow(
                {
                    label: spreadsheet_safe(pair[key])
                    for key, label in CSV_FIELDS.items()
                }
            )


def export_review(config: CaseReviewConfig, output_root: Path) -> Path:
    reference = load_registered_evaluation(config, config.reference_id)
    current = load_registered_evaluation(config, config.current_id)
    pairs = build_pairs(reference, current)
    selected, strata = select_review_sample(
        pairs, seed=config.seed, sample_sizes=config.sample_sizes
    )
    output_root.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix="paired-review-", dir=output_root.resolve()))
    write_csv(directory / "review_sample.csv", selected)
    write_csv(directory / "all_pairs.csv", pairs)
    write_csv(
        directory / "changed_pairs.csv",
        [row for row in pairs if row["group"] in {"regressed", "improved"}],
    )
    with (directory / "all_pairs.jsonl").open("x", encoding="utf-8") as stream:
        for row in pairs:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    template_path = Path(__file__).parent / "templates" / "case_review.html"
    groups = Counter(row["group"] for row in pairs)
    manifest = {
        "schema_version": 1,
        "created_at": datetime.now(UTC).isoformat(),
        "reference_id": config.reference_id,
        "reference_model": reference.summary.get("algorithm", "Initial"),
        "current_model": current.summary.get("algorithm", "当前模型"),
        "current_id": config.current_id,
        "review_sampling_seed": config.seed,
        "requested_quotas": config.sample_sizes,
        "groups": dict(groups),
        "total_pairs": len(pairs),
        "sample_size": len(selected),
        "sample_ids": [row["id"] for row in selected],
        "sampling_strata": strata,
        "selection_scope": "stratified_qualitative_pilot_not_population_error_proportions",
        "source": {
            name: {
                "summary": os.path.relpath(record.summary_path, config.project_root),
                "summary_sha256": record.source_sha256,
                "samples_sha256": record.samples_sha256,
            }
            for name, record in (("reference", reference), ("current", current))
        },
        "generator_sha256": sha256_file(Path(__file__)),
        "config_sha256": sha256_file(config.path),
        "annotation_fields": list(ANNOTATION_FIELDS),
        "annotation_columns": ANNOTATION_FIELDS,
        "viewer_template_sha256": sha256_file(template_path),
        "human_annotations": "all_blank; no human_review_claimed",
        "csv_safety": "Potential spreadsheet formulas are prefixed with apostrophe; verbatim text stays in JSONL/HTML",
    }
    (directory / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (directory / "review.html").write_text(
        render_review_page(manifest, pairs), encoding="utf-8"
    )
    (directory / "review_instructions.txt").write_text(
        "配对复核说明\n\n"
        "1. 用 review.html 并排阅读，在 review_sample.csv 填写试标结果。页面只读，不会读取或保存你对CSV的修改。\n"
        "2. 只填“人工_”开头的列，其余列为自动记录，不修改原始评测分数。所有人工列初始为空。\n"
        "3. 先独立列正确关系式，再引用第一处可验证的问题；分别判断数值正确性和推理自洽性。\n"
        "4. 主错误类型建议：条件理解、数量关系、算术、单位、答案对象、仅格式、截断、叙述矛盾、疑似参考/评分问题、未定。\n"
        "5. 问题所在模型：参照模型/当前模型/两者/参考解/未定；数值判断：正确/错误/不确定；推理质量：自洽/部分错误/不自洽/无法判断。\n"
        "6. 置信度：高/中/低；复核状态：已复核/待二审；填写实际复核人和日期，不把程序生成标为人工复核。\n"
        "7. 40题按定额和稀少转移分层，不能直接按试标比例推断总体原因分布。changed_pairs.csv 是全部变化题，all_pairs.csv 包含控制组。\n"
        "8. CSV潜在公式已用前导单引号保护；原文以HTML/JSONL为准。重新导出会创建新目录，不覆盖已有人工标注。\n",
        encoding="utf-8",
    )
    return directory


def render_review_page(
    manifest: dict[str, Any],
    pairs: list[dict[str, Any]],
    *,
    translations: dict[str, Any] | None = None,
    translation_metadata: dict[str, Any] | None = None,
) -> str:
    """渲染只读页；原始数据和辅助译文分栏存放，绝不覆盖英文内容。"""
    template = (Path(__file__).parent / "templates" / "case_review.html").read_text(
        encoding="utf-8"
    )
    payload = json.dumps(
        {
            "manifest": manifest,
            "pairs": pairs,
            "translations": translations or {},
            "translation_metadata": translation_metadata,
        },
        ensure_ascii=False,
    )
    for character in ("<", ">", "&", chr(0x2028), chr(0x2029)):
        payload = payload.replace(
            character, chr(92) + "u" + format(ord(character), "04x")
        )
    if template.count("@@REVIEW_DATA@@") != 1:
        raise ValueError("Review template must contain exactly one data slot")
    page = template.replace("@@REVIEW_DATA@@", payload)
    if len(page.encode("utf-8")) > 16 * 1024 * 1024:
        raise ValueError("Review HTML exceeds 16 MiB")
    return page
