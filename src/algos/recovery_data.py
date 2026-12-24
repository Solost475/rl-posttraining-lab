"""E9：为同题正例微调和两种 DPO 选出共享正例及可比的两份错解。"""

import random
from typing import Any

from rewards.verifier import VerifierConfig, answers_equal, normalize_answer


def select_triplet(
    question_id: str,
    greedy: dict[str, Any],
    samples: list[dict[str, Any]],
    *,
    seed: int,
    max_negative_token_gap: int,
    verifier: VerifierConfig,
) -> dict[str, Any]:
    """保留原始候选索引，使三组训练使用相同的题目和正例。"""
    outcome = greedy["verification"]["outcome"]
    correct = [i for i, s in enumerate(samples) if s["verification"]["reward"] == 1]
    audit = {
        "id": question_id,
        "greedy_outcome": outcome,
        "sampled_correct": len(correct),
    }
    if outcome == "correct":
        return {**audit, "reason": "greedy_correct"}
    if not correct:
        return {**audit, "reason": "no_correct_sample"}
    if outcome != "incorrect":
        return {**audit, "reason": "invalid_greedy"}

    wrong = [
        i for i, s in enumerate(samples) if s["verification"]["outcome"] == "incorrect"
    ]
    if not wrong:
        return {**audit, "reason": "no_numeric_negative"}

    # 先规范化数值，避免把同一个错解的分数和小数表示当成不同负例。
    original = normalize_answer(greedy["verification"]["extracted_answer"])
    if original is None:
        raise ValueError("Expected a numeric greedy error")
    different = []
    for i in wrong:
        value = normalize_answer(samples[i]["verification"]["extracted_answer"])
        if value is None:
            raise ValueError("Expected a numeric sampled error")
        if not answers_equal(
            value, original, absolute_tolerance=verifier.absolute_tolerance
        ):
            different.append(i)
    if not different:
        return {**audit, "reason": "same_wrong_answer"}

    greedy_tokens = greedy["generation"]["generated_tokens"]
    gaps = {
        i: abs(samples[i]["generation"]["generated_tokens"] - greedy_tokens)
        for i in different
    }
    eligible = [i for i in different if gaps[i] <= max_negative_token_gap]
    if not eligible:
        return {**audit, "reason": "length_gap", "min_token_gap": min(gaps.values())}

    # 正负例独立抽样，复用 E1 题号种子约定，分片和遍历顺序均不影响选择。
    chosen = random.Random(f"{seed}:{question_id}").choice(correct)
    rejected = random.Random(f"{seed}:{question_id}:rejected").choice(eligible)
    return {
        **audit,
        "reason": "included",
        "chosen_index": chosen,
        "sampled_rejected_index": rejected,
        "eligible_negatives": len(eligible),
        "negative_token_gap": gaps[rejected],
    }
