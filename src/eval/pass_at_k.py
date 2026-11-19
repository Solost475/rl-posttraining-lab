"""Pass@k 无偏估计、组内奖励方差分类与初始题目难度分层。"""

import math
from collections import Counter
from fractions import Fraction
from typing import Any, Literal

from rewards.verifier import Outcome

OUTCOMES: tuple[Outcome, ...] = (
    "correct",
    "incorrect",
    "format_failure",
    "parse_failure",
    "truncated",
)
GroupVarianceType = Literal["all_correct", "all_wrong", "mixed"]
DifficultyLevel = Literal["easy", "medium", "hard"]


def estimate_pass_at_k(num_samples: int, num_correct: int, k: int) -> float:
    """计算单道题采样 n 次、答对 c 次时的无偏 Pass@k 估计：1 - C(n-c, k) / C(n, k)。

    为什么不用“只取前 k 条看是否至少对 1 条”：那样浪费了后 n-k 条样本，单题方差大。
    为什么不用 1 - (1 - c/n)^k：因 (1-x)^k 在 k>=2 时严格凸，由 Jensen 不等式 E[(1-c/n)^k] > (1-p)^k，
    会导致 1 - (1 - c/n)^k 系统性低估真实 Pass@k（有偏估计）。
    实现上使用整数精度的 math.comb 与有理数约分后再转 float，避免大 n 时阶乘/浮点上溢，
    也避免比值接近 1 时的浮点灾难性相消（等价于连乘 1 - prod_{i=0..k-1} (n-c-i)/(n-i)）。
    """
    if (
        type(num_samples) is not int
        or type(num_correct) is not int
        or type(k) is not int
    ):
        raise TypeError("num_samples, num_correct, and k must be literal integers")
    if num_samples < 1:
        raise ValueError("num_samples must be at least 1")
    if num_correct < 0 or num_correct > num_samples:
        raise ValueError("num_correct must satisfy 0 <= num_correct <= num_samples")
    if k < 1 or k > num_samples:
        raise ValueError("k must satisfy 1 <= k <= num_samples")

    if num_correct == 0:
        return 0.0
    num_wrong = num_samples - num_correct
    # 错误样本数不足 k 个时，任意抽取 k 个样本必然包含至少 1 个正确样本。
    if num_wrong < k:
        return 1.0
    all_wrong_ratio = Fraction(math.comb(num_wrong, k), math.comb(num_samples, k))
    return float(1 - all_wrong_ratio)


def default_k_values(num_samples: int) -> list[int]:
    """生成不超过 num_samples 的标准 2 的幂次列表（含末尾 num_samples）。"""
    if type(num_samples) is not int or num_samples < 1:
        raise ValueError("num_samples must be a positive integer")
    values: list[int] = []
    current = 1
    while current <= num_samples:
        values.append(current)
        current *= 2
    if values[-1] != num_samples:
        values.append(num_samples)
    return values


def validate_k_values(k_values: list[int], num_samples: int) -> list[int]:
    if not k_values or any(type(k) is not int for k in k_values):
        raise ValueError("k_values must be a nonempty list of integers")
    if any(k < 1 or k > num_samples for k in k_values):
        raise ValueError("Every k in k_values must satisfy 1 <= k <= num_samples")
    if len(set(k_values)) != len(k_values) or list(k_values) != sorted(k_values):
        raise ValueError("k_values must be strictly increasing without duplicates")
    return list(k_values)


def classify_group_variance(num_correct: int, num_samples: int) -> GroupVarianceType:
    """按组内奖励方差分类：全对与全错组方差为 0（GRPO/RLOO 无梯度信号），混合组有信号。"""
    if type(num_samples) is not int or num_samples < 1:
        raise ValueError("num_samples must be at least 1")
    if type(num_correct) is not int or num_correct < 0 or num_correct > num_samples:
        raise ValueError("num_correct must satisfy 0 <= num_correct <= num_samples")
    if num_correct == 0:
        return "all_wrong"
    if num_correct == num_samples:
        return "all_correct"
    return "mixed"


def classify_difficulty(num_correct: int, num_samples: int) -> DifficultyLevel:
    """按 Initial 采样通过率固定划分题目难度（n=8 时：0-2 难，3-5 中，6-8 易）。"""
    if type(num_samples) is not int or num_samples < 1:
        raise ValueError("num_samples must be at least 1")
    if type(num_correct) is not int or num_correct < 0 or num_correct > num_samples:
        raise ValueError("num_correct must satisfy 0 <= num_correct <= num_samples")
    pass_rate = Fraction(num_correct, num_samples)
    if pass_rate <= Fraction(1, 4):
        return "hard"
    if pass_rate >= Fraction(3, 4):
        return "easy"
    return "medium"


def summarize_question_group(
    question_id: str,
    generations: list[dict[str, Any]],
    verifications: list[dict[str, Any]],
    *,
    k_values: list[int],
) -> dict[str, Any]:
    """汇总单道题 n 次采样的结果、无偏 Pass@k、组内奖励标准差与 token/时间开销。"""
    num_samples = len(generations)
    if num_samples < 1 or len(verifications) != num_samples:
        raise ValueError("generations and verifications must be nonempty and aligned")
    validate_k_values(k_values, num_samples)

    outcomes = Counter({name: 0 for name in OUTCOMES})
    correct_count = 0
    for verified in verifications:
        outcome = verified["outcome"]
        if outcome not in OUTCOMES:
            raise ValueError(f"Unknown verification outcome: {outcome}")
        if verified["reward"] != int(outcome == "correct"):
            raise ValueError("Verification reward and outcome disagree")
        outcomes[outcome] += 1
        correct_count += int(verified["reward"])

    pass_rate = correct_count / num_samples
    # 伯努利组内总体标准差 sqrt(p*(1-p))，直观刻画该题组内奖励离散度（p=0.5 时最大为 0.5）。
    reward_std = math.sqrt(pass_rate * (1.0 - pass_rate))
    total_tokens = sum(int(item["generated_tokens"]) for item in generations)
    total_seconds = sum(float(item["generation_seconds"]) for item in generations)

    return {
        "id": question_id,
        "num_samples": num_samples,
        "correct_count": correct_count,
        "pass_rate": pass_rate,
        "reward_std": reward_std,
        "group_type": classify_group_variance(correct_count, num_samples),
        "difficulty": classify_difficulty(correct_count, num_samples),
        "pass_at_k": {
            str(k): estimate_pass_at_k(num_samples, correct_count, k) for k in k_values
        },
        "outcome_counts": dict(outcomes),
        "generated_tokens_total": total_tokens,
        "mean_generated_tokens": total_tokens / num_samples,
        "generation_seconds_total": total_seconds,
    }


def aggregate_sampling_metrics(
    question_summaries: list[dict[str, Any]],
    *,
    num_samples: int,
    k_values: list[int],
) -> dict[str, Any]:
    """跨全部题目汇总 Pass@k、有效组比例（GRPO/DPO）、正样本覆盖率（RSFT）与难度分布。"""
    if not question_summaries:
        raise ValueError("question_summaries must be nonempty")
    validate_k_values(k_values, num_samples)

    num_examples = len(question_summaries)
    total_generations = num_examples * num_samples
    group_counts = Counter({"all_correct": 0, "all_wrong": 0, "mixed": 0})
    difficulty_counts = Counter({"easy": 0, "medium": 0, "hard": 0})
    correct_histogram = Counter({count: 0 for count in range(num_samples + 1)})
    outcome_counts = Counter({name: 0 for name in OUTCOMES})

    total_correct_generations = 0
    for item in question_summaries:
        if item["num_samples"] != num_samples:
            raise ValueError("All question summaries must share the same num_samples")
        c = item["correct_count"]
        total_correct_generations += c
        correct_histogram[c] += 1
        group_counts[item["group_type"]] += 1
        difficulty_counts[item["difficulty"]] += 1
        for name in OUTCOMES:
            outcome_counts[name] += item["outcome_counts"][name]

    pass_at_k = {
        str(k): sum(item["pass_at_k"][str(k)] for item in question_summaries)
        / num_examples
        for k in k_values
    }
    positive_coverage = num_examples - group_counts["all_wrong"]
    zero_variance = group_counts["all_correct"] + group_counts["all_wrong"]

    return {
        "examples": num_examples,
        "num_samples_per_example": num_samples,
        "total_generations": total_generations,
        "mean_sample_accuracy": total_correct_generations / total_generations,
        "pass_at_k": pass_at_k,
        "group_counts": dict(group_counts),
        "group_fractions": {
            key: group_counts[key] / num_examples
            for key in ("all_correct", "all_wrong", "mixed")
        },
        # mixed 组既有对又有错：DPO 可配偏好对，GRPO/RLOO 组内优势非零。
        "effective_group_count": group_counts["mixed"],
        "effective_group_fraction": group_counts["mixed"] / num_examples,
        "zero_variance_group_count": zero_variance,
        "zero_variance_group_fraction": zero_variance / num_examples,
        # 至少答对 1 次（c >= 1）：RSFT 可筛选出至少一条正确自生成轨迹的题目比例。
        "positive_coverage_count": positive_coverage,
        "positive_coverage_fraction": positive_coverage / num_examples,
        "difficulty_counts": dict(difficulty_counts),
        "difficulty_fractions": {
            key: difficulty_counts[key] / num_examples
            for key in ("easy", "medium", "hard")
        },
        "mean_group_reward_std": sum(item["reward_std"] for item in question_summaries)
        / num_examples,
        "correct_count_histogram": [
            {
                "correct_count": count,
                "examples": correct_histogram[count],
                "fraction": correct_histogram[count] / num_examples,
            }
            for count in range(num_samples + 1)
        ],
        "outcome_counts": dict(outcome_counts),
        "outcome_fractions": {
            name: outcome_counts[name] / total_generations for name in OUTCOMES
        },
    }
