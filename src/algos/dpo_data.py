"""DPO 偏好对筛选、编码（与 RSFT-Matched 严格共享 chosen 回答）与右侧 padding 批整理。"""

import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from transformers import PreTrainedTokenizerBase

from eval.gsm8k import render_prompt, sha256_file


@dataclass
class DPOPair:
    question_id: str
    chosen_input_ids: list[int]
    chosen_prompt_length: int
    rejected_input_ids: list[int]
    rejected_prompt_length: int
    rejected_outcome: str
    chosen_pool_tokens: int
    rejected_pool_tokens: int
    ref_chosen_logp: float | None = None
    ref_rejected_logp: float | None = None


def select_and_encode_dpo_pairs(
    pool_summary_path: Path,
    training_rows: list[dict[str, Any]],
    tokenizer: PreTrainedTokenizerBase,
    *,
    expected_train_sha256: str,
    expected_initial_revision: str,
    prompt_template: str,
    max_sequence_length: int,
    selection_seed: int,
    allow_provisional_pool: bool = False,
    prefer_numeric_errors: bool = False,
) -> tuple[list[DPOPair], list[dict[str, Any]], dict[str, Any]]:
    """从共享离线采样池的 mixed 组中为每题构造 1 对 (chosen, rejected) 偏好样本。

    设计对齐要点（对应计划书 E2 与 H3）：
    1. chosen 使用与 RSFT / RSFT-Matched 完全相同的随机种子 `f"{selection_seed}:{qid}"`
       从正确候选集合中抽取，保证 DPO 与 RSFT-Matched 所见题目和 chosen 回答逐字一致，
       从而可以干净地剥离“引入错误回答负样本”的纯贡献。
    2. rejected 使用独立确定性种子 `f"{selection_seed}:{qid}:rejected"` 从同题错误候选
       （reward == 0）中抽取，保留真实错误分布（incorrect/format/parse/truncated）。
    3. 同时记录正负回答的长度差（chosen - rejected）以及被丢弃回答的完整生成 token 成本。
    """
    pool_summary_path = pool_summary_path.expanduser().resolve()
    if pool_summary_path.is_dir():
        pool_summary_path = pool_summary_path / "pool_summary.json"
    pool_summary = json.loads(pool_summary_path.read_text(encoding="utf-8"))

    if pool_summary.get("status") != "completed":
        raise ValueError("DPO requires a completed rollout pool")
    if pool_summary.get("provisional", False) and not allow_provisional_pool:
        raise ValueError(
            "Formal DPO requires a full non-provisional rollout pool; pass --limit for provisional checks"
        )
    if pool_summary.get("initial_revision") != expected_initial_revision:
        raise ValueError("Rollout pool does not originate from the shared Initial")
    if pool_summary.get("train_sha256") != expected_train_sha256:
        raise ValueError(
            "Rollout pool train_sha256 does not match frozen training split"
        )
    if (
        pool_summary.get("rollout_parameters", {}).get("prompt_template")
        != prompt_template
    ):
        raise ValueError("Rollout pool prompt_template differs from training protocol")

    pool_path = (pool_summary_path.parent / pool_summary["pool_file"]).resolve()
    if sha256_file(pool_path) != pool_summary.get("pool_sha256"):
        raise ValueError("Rollout pool.jsonl SHA-256 does not match pool_summary.json")

    pool_by_id: dict[str, dict[str, Any]] = {}
    with pool_path.open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            pool_by_id[record["id"]] = record

    pairs: list[DPOPair] = []
    audit: list[dict[str, Any]] = []
    all_wrong_questions = 0
    all_correct_questions = 0
    too_long_questions = 0
    subset_pool_tokens = 0
    subset_pool_seconds = 0.0
    selected_chosen_pool_tokens = 0
    selected_rejected_pool_tokens = 0
    rejected_outcomes: Counter[str] = Counter()

    for row in training_rows:
        qid = row["id"]
        if qid not in pool_by_id:
            raise ValueError(f"Training question missing from rollout pool: {qid}")
        pool_record = pool_by_id[qid]
        group_summary = pool_record["summary"]
        subset_pool_tokens += int(group_summary["generated_tokens_total"])
        subset_pool_seconds += float(group_summary["generation_seconds_total"])

        correct_candidates = [
            sample
            for sample in pool_record["samples"]
            if sample["verification"]["outcome"] == "correct"
            and sample["verification"]["reward"] == 1
        ]
        wrong_candidates = [
            sample
            for sample in pool_record["samples"]
            if sample["verification"]["reward"] == 0
        ]

        if not correct_candidates:
            all_wrong_questions += 1
            audit.append(
                {
                    "id": qid,
                    "included": False,
                    "reason": "all_wrong_no_chosen",
                    "chosen_input_tokens": 0,
                    "rejected_input_tokens": 0,
                }
            )
            continue
        if not wrong_candidates:
            all_correct_questions += 1
            audit.append(
                {
                    "id": qid,
                    "included": False,
                    "reason": "all_correct_no_rejected",
                    "chosen_input_tokens": 0,
                    "rejected_input_tokens": 0,
                }
            )
            continue

        # 与 src/algos/rsft.py 保持完全相同的 chosen 抽取规则，保证 E2 RSFT-Matched 严格对齐。
        chosen = random.Random(f"{selection_seed}:{qid}").choice(correct_candidates)
        rejected = random.Random(f"{selection_seed}:{qid}:rejected").choice(
            wrong_candidates
        )
        # E7 对照只替换可替换的非数值负例，保留原有正例和已经选中的数值错解。
        if prefer_numeric_errors and rejected["verification"]["outcome"] != "incorrect":
            numeric_errors = [
                sample
                for sample in wrong_candidates
                if sample["verification"]["outcome"] == "incorrect"
            ]
            if numeric_errors:
                rejected = random.Random(f"{selection_seed}:{qid}:numeric").choice(
                    numeric_errors
                )

        messages = [
            {"role": "user", "content": render_prompt(prompt_template, row["question"])}
        ]
        prompt_ids = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=False
        )
        chosen_full = tokenizer.apply_chat_template(
            [
                *messages,
                {
                    "role": "assistant",
                    "content": chosen["generation"]["generated_text"],
                },
            ],
            tokenize=True,
            add_generation_prompt=False,
            return_dict=False,
        )
        rejected_full = tokenizer.apply_chat_template(
            [
                *messages,
                {
                    "role": "assistant",
                    "content": rejected["generation"]["generated_text"],
                },
            ],
            tokenize=True,
            add_generation_prompt=False,
            return_dict=False,
        )
        for label, seq in (("chosen", chosen_full), ("rejected", rejected_full)):
            if (
                not prompt_ids
                or seq[: len(prompt_ids)] != prompt_ids
                or len(seq) <= len(prompt_ids)
            ):
                raise ValueError(
                    f"Chat template has no stable {label} response boundary: {qid}"
                )

        included = (
            len(chosen_full) <= max_sequence_length
            and len(rejected_full) <= max_sequence_length
        )
        chosen_pool_toks = int(chosen["generation"]["generated_tokens"])
        rejected_pool_toks = int(rejected["generation"]["generated_tokens"])
        rej_outcome = str(rejected["verification"]["outcome"])

        if included:
            pairs.append(
                DPOPair(
                    question_id=qid,
                    chosen_input_ids=list(chosen_full),
                    chosen_prompt_length=len(prompt_ids),
                    rejected_input_ids=list(rejected_full),
                    rejected_prompt_length=len(prompt_ids),
                    rejected_outcome=rej_outcome,
                    chosen_pool_tokens=chosen_pool_toks,
                    rejected_pool_tokens=rejected_pool_toks,
                )
            )
            selected_chosen_pool_tokens += chosen_pool_toks
            selected_rejected_pool_tokens += rejected_pool_toks
            rejected_outcomes[rej_outcome] += 1
        else:
            too_long_questions += 1

        audit.append(
            {
                "id": qid,
                "included": included,
                "reason": "included" if included else "sequence_too_long",
                "chosen_sample_index": int(chosen["generation"]["sample_index"]),
                "rejected_sample_index": int(rejected["generation"]["sample_index"]),
                "rejected_outcome": rej_outcome,
                "chosen_input_tokens": len(chosen_full),
                "rejected_input_tokens": len(rejected_full),
                "chosen_response_tokens": len(chosen_full) - len(prompt_ids),
                "rejected_response_tokens": len(rejected_full) - len(prompt_ids),
                "response_length_diff_chosen_minus_rejected": (
                    len(chosen_full) - len(rejected_full)
                ),
            }
        )

    if not pairs:
        raise ValueError("No DPO preference pairs remained after filtering")

    selected_total_pool_tokens = (
        selected_chosen_pool_tokens + selected_rejected_pool_tokens
    )
    mean_chosen_resp = sum(
        len(p.chosen_input_ids) - p.chosen_prompt_length for p in pairs
    ) / len(pairs)
    mean_rejected_resp = sum(
        len(p.rejected_input_ids) - p.rejected_prompt_length for p in pairs
    ) / len(pairs)

    provenance = {
        "pool_summary_sha256": sha256_file(pool_summary_path),
        "pool_sha256": pool_summary["pool_sha256"],
        "pool_num_samples": pool_summary["rollout_parameters"]["num_samples"],
        "pool_temperature": pool_summary["rollout_parameters"]["temperature"],
        "selection_seed": selection_seed,
        "evaluated_pool_questions": len(training_rows),
        "pool_generated_tokens_total": subset_pool_tokens,
        "pool_generation_seconds_total": subset_pool_seconds,
        "dpo_included_pairs": len(pairs),
        "dpo_excluded_all_wrong_questions": all_wrong_questions,
        "dpo_excluded_all_correct_questions": all_correct_questions,
        "dpo_excluded_too_long_questions": too_long_questions,
        "dpo_selected_chosen_tokens": selected_chosen_pool_tokens,
        "dpo_selected_rejected_tokens": selected_rejected_pool_tokens,
        "dpo_selected_response_tokens": selected_total_pool_tokens,
        "dpo_discarded_response_tokens": (
            subset_pool_tokens - selected_total_pool_tokens
        ),
        "mean_chosen_response_tokens": mean_chosen_resp,
        "mean_rejected_response_tokens": mean_rejected_resp,
        "mean_length_diff_chosen_minus_rejected": (
            mean_chosen_resp - mean_rejected_resp
        ),
        "rejected_outcome_counts": dict(rejected_outcomes),
    }
    return pairs, audit, provenance


def _pad_right(
    sequences: list[list[int]], pad_id: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """训练与参考前向均采用右侧 padding，与 build_response_labels 契约一致。"""
    width = max(len(seq) for seq in sequences)
    input_ids = torch.full((len(sequences), width), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(sequences), width), dtype=torch.long)
    for idx, seq in enumerate(sequences):
        length = len(seq)
        input_ids[idx, :length] = torch.tensor(seq, dtype=torch.long)
        attention_mask[idx, :length] = 1
    return input_ids, attention_mask


class DPOCollator:
    def __init__(self, pad_id: int) -> None:
        self.pad_id = pad_id

    def __call__(self, batch: list[DPOPair]) -> dict[str, Any]:
        chosen_ids, chosen_mask = _pad_right(
            [item.chosen_input_ids for item in batch], self.pad_id
        )
        rejected_ids, rejected_mask = _pad_right(
            [item.rejected_input_ids for item in batch], self.pad_id
        )
        result: dict[str, Any] = {
            "ids": [item.question_id for item in batch],
            "chosen_input_ids": chosen_ids,
            "chosen_attention_mask": chosen_mask,
            "chosen_prompt_lengths": torch.tensor(
                [item.chosen_prompt_length for item in batch], dtype=torch.long
            ),
            "rejected_input_ids": rejected_ids,
            "rejected_attention_mask": rejected_mask,
            "rejected_prompt_lengths": torch.tensor(
                [item.rejected_prompt_length for item in batch], dtype=torch.long
            ),
        }
        if all(
            item.ref_chosen_logp is not None and item.ref_rejected_logp is not None
            for item in batch
        ):
            result["ref_chosen_logps"] = torch.tensor(
                [float(item.ref_chosen_logp) for item in batch], dtype=torch.float32
            )
            result["ref_rejected_logps"] = torch.tensor(
                [float(item.ref_rejected_logp) for item in batch], dtype=torch.float32
            )
        return result
