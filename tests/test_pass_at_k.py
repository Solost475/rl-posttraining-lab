"""无偏 Pass@k 手算样例、组内方差分类、初始难度分层与汇总回归测试。"""

import math

import pytest

from eval.pass_at_k import (
    aggregate_sampling_metrics,
    classify_difficulty,
    classify_group_variance,
    default_k_values,
    estimate_pass_at_k,
    summarize_question_group,
    validate_k_values,
)


@pytest.mark.parametrize(
    ("num_samples", "num_correct", "k", "expected"),
    [
        # 全错组：任意 k 的 Pass@k 必为 0
        (8, 0, 1, 0.0),
        (8, 0, 4, 0.0),
        (8, 0, 8, 0.0),
        # 全对组：任意 k 的 Pass@k 必为 1
        (8, 8, 1, 1.0),
        (8, 8, 4, 1.0),
        (8, 8, 8, 1.0),
        # 错误数 n-c < k 时，抽 k 个必含至少 1 个正确解
        (8, 6, 3, 1.0),
        (8, 1, 8, 1.0),
        # k=1 时退化为单次采样经验通过率 c/n
        (8, 3, 1, 3 / 8),
        (16, 5, 1, 5 / 16),
        # 手算样例 1：n=4, c=1, k=2 -> 1 - C(3,2)/C(4,2) = 1 - 3/6 = 0.5
        (4, 1, 2, 0.5),
        # 手算样例 2：n=8, c=2, k=4 -> 1 - C(6,4)/C(8,4) = 1 - 15/70 = 55/70 = 11/14
        (8, 2, 4, 11 / 14),
        # 手算样例 3：n=8, c=3, k=2 -> 1 - C(5,2)/C(8,2) = 1 - 10/28 = 18/28 = 9/14
        (8, 3, 2, 9 / 14),
        # 手算样例 4：n=16, c=3, k=4 -> 1 - C(13,4)/C(16,4) = 1 - 715/1820 = 17/28
        (16, 3, 4, 17 / 28),
    ],
)
def test_hand_calculated_pass_at_k_examples(
    num_samples: int, num_correct: int, k: int, expected: float
) -> None:
    assert estimate_pass_at_k(num_samples, num_correct, k) == pytest.approx(
        expected, rel=0, abs=1e-15
    )


def test_pass_at_k_is_monotone_in_k_and_c_and_handles_large_combinatorics() -> None:
    # C(2000, 500) 远超 IEEE-754 float64 上限 (~1.8e308)，直接 float(comb) 会 OverflowError
    large_val = estimate_pass_at_k(2000, 10, 500)
    expected_product = 1.0 - math.prod((1990 - i) / (2000 - i) for i in range(500))
    assert large_val == pytest.approx(expected_product, rel=1e-12)

    by_k = [estimate_pass_at_k(8, 2, k) for k in range(1, 9)]
    assert by_k == sorted(by_k)
    by_c = [estimate_pass_at_k(8, c, 4) for c in range(9)]
    assert by_c == sorted(by_c)


@pytest.mark.parametrize(
    ("num_samples", "num_correct", "k", "exc_type"),
    [
        (0, 0, 1, ValueError),
        (8, -1, 1, ValueError),
        (8, 9, 1, ValueError),
        (8, 2, 0, ValueError),
        (8, 2, 9, ValueError),
        (True, 1, 1, TypeError),
        (8, False, 1, TypeError),
        (8, 2, 2.0, TypeError),
    ],
)
def test_pass_at_k_rejects_invalid_inputs(
    num_samples: object,
    num_correct: object,
    k: object,
    exc_type: type[Exception],
) -> None:
    with pytest.raises(exc_type):
        estimate_pass_at_k(num_samples, num_correct, k)  # type: ignore[arg-type]


def test_default_and_validated_k_values() -> None:
    assert default_k_values(1) == [1]
    assert default_k_values(8) == [1, 2, 4, 8]
    assert default_k_values(10) == [1, 2, 4, 8, 10]
    assert default_k_values(16) == [1, 2, 4, 8, 16]
    assert validate_k_values([1, 2, 4, 8], 8) == [1, 2, 4, 8]

    for bad in ([], [0, 1], [1, 9], [2, 2], [4, 2], [True]):
        with pytest.raises(ValueError):
            validate_k_values(bad, 8)  # type: ignore[arg-type]


def test_group_variance_and_difficulty_stratification_for_n8() -> None:
    assert classify_group_variance(0, 8) == "all_wrong"
    assert classify_group_variance(8, 8) == "all_correct"
    for c in range(1, 8):
        assert classify_group_variance(c, 8) == "mixed"

    # n=8 时：0,1,2 -> hard (<=0.25)；3,4,5 -> medium；6,7,8 -> easy (>=0.75)
    assert [classify_difficulty(c, 8) for c in range(9)] == [
        "hard",
        "hard",
        "hard",
        "medium",
        "medium",
        "medium",
        "easy",
        "easy",
        "easy",
    ]


def test_question_and_dataset_aggregation_matches_hand_calculations() -> None:
    def make_group(
        qid: str, outcomes: list[str], tokens: int = 100
    ) -> dict[str, object]:
        generations = [
            {"generated_tokens": tokens, "generation_seconds": 0.5} for _ in outcomes
        ]
        verifications = [
            {"outcome": outcome, "reward": int(outcome == "correct")}
            for outcome in outcomes
        ]
        return summarize_question_group(
            qid, generations, verifications, k_values=[1, 2, 4]
        )

    # 构造 4 道题（每题 n=4）：
    # q0: 全错 (0/4) -> hard, all_wrong, pass@[1,2,4] = [0, 0, 0]
    # q1: 1 对 3 错 (1/4) -> hard (0.25), mixed, pass@[1,2,4] = [0.25, 0.5, 1.0]
    # q2: 2 对 2 错 (2/4) -> medium (0.5), mixed, pass@[1,2,4] = [0.5, 5/6, 1.0]
    # q3: 全对 (4/4) -> easy (1.0), all_correct, pass@[1,2,4] = [1.0, 1.0, 1.0]
    summaries = [
        make_group("q0", ["incorrect", "incorrect", "truncated", "format_failure"]),
        make_group("q1", ["correct", "incorrect", "incorrect", "parse_failure"]),
        make_group("q2", ["correct", "correct", "incorrect", "incorrect"]),
        make_group("q3", ["correct", "correct", "correct", "correct"]),
    ]

    metrics = aggregate_sampling_metrics(summaries, num_samples=4, k_values=[1, 2, 4])
    assert metrics["examples"] == 4
    assert metrics["total_generations"] == 16
    # 总正确样本 = 0 + 1 + 2 + 4 = 7 / 16
    assert metrics["mean_sample_accuracy"] == pytest.approx(7 / 16)
    # Pass@1 的无偏估计跨题均值严格等于 mean_sample_accuracy
    assert metrics["pass_at_k"]["1"] == pytest.approx(7 / 16)
    assert metrics["pass_at_k"]["2"] == pytest.approx((0.0 + 0.5 + 5 / 6 + 1.0) / 4)
    assert metrics["pass_at_k"]["4"] == pytest.approx(0.75)

    assert metrics["group_counts"] == {"all_correct": 1, "all_wrong": 1, "mixed": 2}
    assert metrics["effective_group_fraction"] == pytest.approx(0.5)
    assert metrics["zero_variance_group_fraction"] == pytest.approx(0.5)
    # RSFT 可覆盖题目：q1, q2, q3 共 3/4 = 0.75
    assert metrics["positive_coverage_count"] == 3
    assert metrics["positive_coverage_fraction"] == pytest.approx(0.75)
    assert metrics["difficulty_counts"] == {"hard": 2, "medium": 1, "easy": 1}
    assert metrics["outcome_counts"] == {
        "correct": 7,
        "incorrect": 6,
        "truncated": 1,
        "format_failure": 1,
        "parse_failure": 1,
    }
