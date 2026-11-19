"""RSFT（拒绝采样微调）与 RSFT-Matched 数据筛选及编码。"""

import json
import random
from pathlib import Path
from typing import Any, Literal

from transformers import PreTrainedTokenizerBase

from algos.sft_data import SFTExample
from eval.gsm8k import render_prompt, sha256_file

RSFTSelectionStrategy = Literal["random_correct", "shortest_correct"]
SUPPORTED_RSFT_STRATEGIES = ("random_correct", "shortest_correct")


def select_and_encode_rsft_examples(
    pool_summary_path: Path,
    training_rows: list[dict[str, Any]],
    tokenizer: PreTrainedTokenizerBase,
    *,
    expected_train_sha256: str,
    expected_initial_revision: str,
    prompt_template: str,
    max_sequence_length: int,
    selection_seed: int,
    selection_strategy: str = "random_correct",
    matched_only: bool = False,
    allow_provisional_pool: bool = False,
) -> tuple[list[SFTExample], list[dict[str, Any]], dict[str, Any]]:
    """从共享离线采样池中筛选每题 1 条正确自生成回答并编码为 SFTExample。

    设计要点：
    1. 模型自己生成的正确回答天然保持其原有的分步 Markdown/LaTeX 风格，避免官方参考解
       `<<算式=结果>>` 短格式带来的分布冲突。
    2. matched_only=False 对应主比较 RSFT（覆盖所有 c >= 1 的题）；
       matched_only=True 对应 E2 的 RSFT-Matched（只取 1 <= c <= G-1 的混合组，与 DPO 严格同题池）。
    3. 所有落选回答与全错题的生成 token 全部记入 rsft_discarded_response_tokens，保证成本口径完整。
    """
    if selection_strategy not in SUPPORTED_RSFT_STRATEGIES:
        raise ValueError(
            f"selection_strategy must be one of {SUPPORTED_RSFT_STRATEGIES}"
        )
    if type(matched_only) is not bool:
        raise ValueError("matched_only must be a literal boolean")

    pool_summary_path = pool_summary_path.expanduser().resolve()
    if pool_summary_path.is_dir():
        pool_summary_path = pool_summary_path / "pool_summary.json"
    pool_summary = json.loads(pool_summary_path.read_text(encoding="utf-8"))

    if pool_summary.get("status") != "completed":
        raise ValueError("RSFT requires a completed rollout pool")
    if pool_summary.get("provisional", False) and not allow_provisional_pool:
        raise ValueError(
            "Formal RSFT requires a full non-provisional rollout pool; pass --limit for provisional checks"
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

    examples: list[SFTExample] = []
    audit: list[dict[str, Any]] = []
    no_correct_questions = 0
    excluded_all_correct_questions = 0
    excluded_too_long_questions = 0
    selected_response_tokens_from_pool = 0
    subset_pool_tokens = 0
    subset_pool_seconds = 0.0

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
        if not correct_candidates:
            no_correct_questions += 1
            audit.append(
                {
                    "id": qid,
                    "included": False,
                    "reason": "no_correct_rollout",
                    "correct_candidates": 0,
                    "input_tokens": 0,
                    "prompt_tokens": 0,
                    "response_tokens": 0,
                }
            )
            continue

        if matched_only and len(correct_candidates) == group_summary["num_samples"]:
            # RSFT-Matched 排除全对组，保证与 DPO 偏好对所见题目集合完全一致。
            excluded_all_correct_questions += 1
            audit.append(
                {
                    "id": qid,
                    "included": False,
                    "reason": "all_correct_excluded_for_matched",
                    "correct_candidates": len(correct_candidates),
                    "input_tokens": 0,
                    "prompt_tokens": 0,
                    "response_tokens": 0,
                }
            )
            continue

        if selection_strategy == "shortest_correct":
            chosen = min(
                correct_candidates,
                key=lambda item: (
                    int(item["generation"]["generated_tokens"]),
                    int(item["generation"]["sample_index"]),
                ),
            )
        else:
            # 按 (selection_seed, 题目 ID) 独立构造确定性 RNG，保证子集或顺序调整不影响单题抽样结果。
            rng = random.Random(f"{selection_seed}:{qid}")
            chosen = rng.choice(correct_candidates)

        chosen_gen = chosen["generation"]
        chosen_text = chosen_gen["generated_text"]
        messages = [
            {"role": "user", "content": render_prompt(prompt_template, row["question"])}
        ]
        prompt_ids = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=False
        )
        full_ids = tokenizer.apply_chat_template(
            [*messages, {"role": "assistant", "content": chosen_text}],
            tokenize=True,
            add_generation_prompt=False,
            return_dict=False,
        )
        if (
            not prompt_ids
            or full_ids[: len(prompt_ids)] != prompt_ids
            or len(full_ids) <= len(prompt_ids)
        ):
            raise ValueError(f"Chat template has no stable response boundary: {qid}")

        included = len(full_ids) <= max_sequence_length
        if included:
            examples.append(SFTExample(qid, full_ids, len(prompt_ids)))
            selected_response_tokens_from_pool += int(chosen_gen["generated_tokens"])
        else:
            excluded_too_long_questions += 1

        audit.append(
            {
                "id": qid,
                "included": included,
                "reason": "included" if included else "sequence_too_long",
                "selected_sample_index": int(chosen_gen["sample_index"]),
                "correct_candidates": len(correct_candidates),
                "input_tokens": len(full_ids),
                "prompt_tokens": len(prompt_ids),
                "response_tokens": len(full_ids) - len(prompt_ids),
            }
        )

    if not examples:
        raise ValueError("No RSFT examples remained after filtering")

    provenance = {
        "pool_summary_sha256": sha256_file(pool_summary_path),
        "pool_sha256": pool_summary["pool_sha256"],
        "pool_num_samples": pool_summary["rollout_parameters"]["num_samples"],
        "pool_temperature": pool_summary["rollout_parameters"]["temperature"],
        "selection_seed": selection_seed,
        "selection_strategy": selection_strategy,
        "matched_only": matched_only,
        "evaluated_pool_questions": len(training_rows),
        "pool_generated_tokens_total": subset_pool_tokens,
        "pool_generation_seconds_total": subset_pool_seconds,
        "rsft_included_questions": len(examples),
        "rsft_no_correct_questions": no_correct_questions,
        "rsft_excluded_all_correct_questions": excluded_all_correct_questions,
        "rsft_excluded_too_long_questions": excluded_too_long_questions,
        "rsft_selected_response_tokens": selected_response_tokens_from_pool,
        "rsft_discarded_response_tokens": (
            subset_pool_tokens - selected_response_tokens_from_pool
        ),
    }
    return examples, audit, provenance
