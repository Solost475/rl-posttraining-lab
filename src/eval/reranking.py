"""E7：只依据候选文本及模型分数选解，完成选择后才读取正确性。"""

import math
from collections import Counter
from fractions import Fraction
from itertools import combinations
from statistics import mean

from eval.pass_at_k import estimate_pass_at_k
from rewards.verifier import extract_boxed_answer, normalize_answer


def candidate_answer(text: str, truncated: bool) -> Fraction | None:
    if truncated:
        return None
    return normalize_answer(extract_boxed_answer(text) or "")


def select_candidates(
    indices: tuple[int, ...],
    answers: list[Fraction | None],
    scores: dict[str, list[float]],
) -> dict[str, int | None]:
    """票数或打分相同取最早采样的候选。过滤后无解则本题计错。"""
    valid = [i for i in indices if answers[i] is not None]
    counts = Counter(answers[i] for i in valid)
    picks = {"vote": max(valid, key=lambda i: counts[answers[i]], default=None)}
    for name, values in scores.items():
        picks[name] = max(indices, key=values.__getitem__)
        picks[name + "_valid"] = max(valid, key=values.__getitem__, default=None)
    return picks


def evaluate_group(
    answers: list[Fraction | None],
    scores: dict[str, list[float]],
    rewards: list[int],
    budgets: list[int],
) -> dict[str, dict[str, float]]:
    """穷举同一题的所有 N 子集，消除抽取 N 条时的额外随机性。"""
    n = len(answers)
    if len(rewards) != n or not n or any(y not in (0, 1) for y in rewards):
        raise ValueError("Expected one binary outcome per candidate")
    if any(len(xs) != n or not all(map(math.isfinite, xs)) for xs in scores.values()):
        raise ValueError("Incomplete or non-finite candidate scores")
    result = {}
    for k in budgets:
        stats = {
            "random": mean(rewards),
            "pass": estimate_pass_at_k(n, sum(rewards), k),
        }
        counts = Counter()
        for indices in combinations(range(n), k):
            for name, pick in select_candidates(indices, answers, scores).items():
                counts[name] += rewards[pick] if pick is not None else 0
        stats.update({key: hits / math.comb(n, k) for key, hits in counts.items()})
        result[str(k)] = stats
    return result
