from fractions import Fraction

import pytest

from eval.reranking import candidate_answer, evaluate_group, select_candidates


def test_vote_normalizes_numbers_skips_invalid_and_breaks_ties_by_order() -> None:
    answers = [
        candidate_answer(r"\boxed{1/2}", False),
        candidate_answer(r"\boxed{0.5}", False),
        candidate_answer(r"\boxed{1}", True),
        candidate_answer("no box", False),
        Fraction(7),
    ]
    assert answers == [Fraction(1, 2), Fraction(1, 2), None, None, 7]
    scores = {"rm": [-0.2, 1.2, 2.0, 0.3, 0.1]}
    assert select_candidates((0, 1, 2, 3, 4), answers, scores) == {
        "vote": 0,
        "rm": 2,
        "rm_valid": 1,
    }
    assert select_candidates((2, 3), answers, scores) == {
        "vote": None,
        "rm": 2,
        "rm_valid": None,
    }
    assert select_candidates((0, 4), answers, scores)["vote"] == 0


def test_best_of_n_uses_identical_subsets_and_only_pass_uses_oracle() -> None:
    ans = [Fraction(1), Fraction(2), Fraction(2)]
    scores = {"rm": [0.1, 0.5, 0.3]}
    result = evaluate_group(ans, scores, [1, 0, 0], [1, 2, 3])
    assert result["1"]["rm"] == pytest.approx(1 / 3)
    assert result["2"]["rm"] == 0
    assert result["2"]["pass"] == pytest.approx(2 / 3)
    assert result["2"]["vote"] == pytest.approx(2 / 3)
    assert result["3"]["pass"] == 1
    assert result["3"]["vote"] == result["3"]["rm"] == 0
    assert result["3"]["random"] == pytest.approx(1 / 3)
    with pytest.raises(ValueError, match="non-finite"):
        evaluate_group(ans, {"rm": [0.5, float("nan"), 0.0]}, [1, 0, 0], [1])
