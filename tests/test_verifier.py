import json
from fractions import Fraction
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from rewards import verifier

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CASE_DATA = json.loads(
    (Path(__file__).parent / "fixtures" / "verifier_cases.json").read_text(
        encoding="utf-8"
    )
)
CASES = CASE_DATA["cases"]


@pytest.fixture
def config() -> verifier.VerifierConfig:
    return verifier.load_verifier_config(PROJECT_ROOT / "configs" / "verifier.yaml")


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_verifier_contract_case(
    case: dict[str, Any], config: verifier.VerifierConfig
) -> None:
    result = verifier.verify_response(
        case["response"],
        case["reference_solution"],
        truncated=case["truncated"],
        config=config,
    )
    assert result.outcome == case["expected_outcome"]
    assert result.reward == int(case["expected_outcome"] == "correct")


def test_case_metadata_is_complete() -> None:
    assert len(CASES) >= 50
    assert len({case["id"] for case in CASES}) == len(CASES)
    assert all(isinstance(case["manually_checked"], bool) for case in CASES)
    assert all(isinstance(case["truncated"], bool) for case in CASES)


def test_manual_review_requirement() -> None:
    checked = sum(case["manually_checked"] for case in CASES)
    if checked < 20:
        pytest.skip(f"人工核对尚未完成：{checked}/20；不能标记验证器已验收")
    assert checked >= 20


@pytest.mark.parametrize(
    "response,expected",
    [
        (r"\boxed{5}", "5"),
        (r"\boxed{ 5 }", "5"),
        (r"\boxed{4} then \boxed{5}", "5"),
        (r"\boxed{\frac{1}{2}}", r"\frac{1}{2}"),
        (r"\boxed{5} then \boxed{6", None),
        ("The answer is 5", None),
        (r"\boxed{   }", None),
    ],
)
def test_extract_boxed_answer_contract(response: str, expected: str | None) -> None:
    assert verifier.extract_boxed_answer(response) == expected


@pytest.mark.parametrize(
    "solution,expected",
    [
        ("Reference reasoning.\n#### 5", "5"),
        ("#### 2\nCorrection.\n#### -3", "-3"),
        ("No final-answer marker", None),
        ("####  ", None),
    ],
)
def test_extract_reference_answer_contract(solution: str, expected: str | None) -> None:
    assert verifier.extract_reference_answer(solution) == expected


@pytest.mark.parametrize(
    "answer,expected",
    [
        ("1,200", Fraction(1200)),
        ("$1.25", Fraction(5, 4)),
        (r"\frac{1}{2}", Fraction(1, 2)),
        ("25%", Fraction(25)),
        ("-0.125", Fraction(-1, 8)),
        ("1/0", None),
        ("2+3", None),
        ("NaN", None),
    ],
)
def test_normalize_answer_contract(answer: str, expected: Fraction | None) -> None:
    result = verifier.normalize_answer(answer)
    assert result == expected
    if expected is not None:
        assert isinstance(result, Fraction)


@pytest.mark.parametrize(
    "prediction,reference,expected",
    [
        (Fraction(1), Fraction(1), True),
        (Fraction(1000000), Fraction(1000001), False),
        (Fraction(10**12), Fraction(10**12 + 1), False),
        (Fraction(1000001, 1000000), Fraction(1), True),
        (Fraction(1000002, 1000000), Fraction(1), False),
    ],
)
def test_answers_equal_contract(
    prediction: Fraction,
    reference: Fraction,
    expected: bool,
    config: verifier.VerifierConfig,
) -> None:
    assert (
        verifier.answers_equal(
            prediction,
            reference,
            absolute_tolerance=config.absolute_tolerance,
        )
        is expected
    )


@pytest.fixture
def rules(monkeypatch: pytest.MonkeyPatch) -> dict[str, Mock]:
    # 替身隔离流程记账，解析正确性由上面的真实合同用例验证。
    replacements = {
        "extract_boxed_answer": Mock(return_value="5"),
        "extract_reference_answer": Mock(return_value="5"),
        "normalize_answer": Mock(return_value=Fraction(5)),
        "answers_equal": Mock(return_value=True),
    }
    for name, replacement in replacements.items():
        monkeypatch.setattr(verifier, name, replacement)
    return replacements


@pytest.mark.parametrize("correct", [True, False])
def test_reward_and_outcome_follow_comparison(
    correct: bool,
    rules: dict[str, Mock],
    config: verifier.VerifierConfig,
) -> None:
    rules["answers_equal"].return_value = correct

    result = verifier.verify_response(
        "model response", "reference solution", config=config
    )

    assert result.reward == int(correct)
    assert result.outcome == ("correct" if correct else "incorrect")
    rules["answers_equal"].assert_called_once_with(
        Fraction(5), Fraction(5), absolute_tolerance=config.absolute_tolerance
    )


def test_truncated_response_does_not_call_parsers(
    rules: dict[str, Mock], config: verifier.VerifierConfig
) -> None:
    result = verifier.verify_response(
        "anything", "anything", truncated=True, config=config
    )

    assert result.reward == 0
    assert result.outcome == "truncated"
    for rule in rules.values():
        rule.assert_not_called()


def test_missing_box_records_format_failure(
    rules: dict[str, Mock], config: verifier.VerifierConfig
) -> None:
    rules["extract_boxed_answer"].return_value = None

    result = verifier.verify_response("response", "reference", config=config)

    assert result.reward == 0
    assert result.outcome == "format_failure"
    rules["answers_equal"].assert_not_called()


def test_invalid_prediction_records_parse_failure(
    rules: dict[str, Mock], config: verifier.VerifierConfig
) -> None:
    rules["normalize_answer"].side_effect = [Fraction(5), None]

    result = verifier.verify_response("response", "reference", config=config)

    assert result.reward == 0
    assert result.outcome == "parse_failure"
    rules["answers_equal"].assert_not_called()


@pytest.mark.parametrize("invalid_part", ["extraction", "normalization"])
def test_invalid_reference_is_data_error_not_model_error(
    invalid_part: str,
    rules: dict[str, Mock],
    config: verifier.VerifierConfig,
) -> None:
    if invalid_part == "extraction":
        rules["extract_reference_answer"].return_value = None
    else:
        rules["normalize_answer"].return_value = None

    with pytest.raises(ValueError, match="Reference"):
        verifier.verify_response("response", "invalid reference", config=config)

    rules["extract_boxed_answer"].assert_not_called()
    rules["answers_equal"].assert_not_called()


def test_verifier_config_keeps_exact_absolute_tolerance(
    config: verifier.VerifierConfig,
) -> None:
    assert config.absolute_tolerance == Fraction(1, 1000000)


def test_negative_tolerance_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "invalid.yaml"
    path.write_text('absolute_tolerance: "-0.1"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="nonnegative"):
        verifier.load_verifier_config(path)


@pytest.mark.parametrize(
    "response,expected",
    [
        (r"\\boxed{5}", None),
        (r"\boxedness{5}", None),
        (r"\boxed{5} then \boxed 6", None),
        ("\\boxed \n {5}", "5"),
        (r"\boxed{\{5\}}", r"\{5\}"),
    ],
)
def test_boxed_parser_rejects_escaped_or_malformed_commands(
    response: str, expected: str | None
) -> None:
    assert verifier.extract_boxed_answer(response) == expected


def test_reference_does_not_fall_back_before_empty_last_marker() -> None:
    assert verifier.extract_reference_answer("#### 5\n#### ") is None


@pytest.mark.parametrize(
    "answer,expected",
    [
        (r"\$1,200", Fraction(1200)),
        (r"\(0.5\)", Fraction(1, 2)),
        (r"\mathrm{5}", Fraction(5)),
        (r"\frac{1}{2}\text{kg}", Fraction(1, 2)),
        (r"-\frac{1}{2}", Fraction(-1, 2)),
        (r"\frac{1}{-2}", Fraction(-1, 2)),
        ("3 / 4", Fraction(3, 4)),
        ("−.125", Fraction(-1, 8)),
    ],
)
def test_common_numeric_decorations_are_exact(answer: str, expected: Fraction) -> None:
    result = verifier.normalize_answer(answer)
    assert isinstance(result, Fraction)
    assert result == expected


@pytest.mark.parametrize(
    "answer",
    [
        "12,34",
        "3, 4",
        "5 or 6",
        "5 plus six",
        "1/2/3",
        r"\frac{1}{0}",
        r"\frac{1}{2}+1",
        "5 million",
        "1e10000000",
        "5²",
        "__import__('os').getcwd()",
    ],
)
def test_ambiguous_expressions_and_unsafe_numbers_are_rejected(answer: str) -> None:
    assert verifier.normalize_answer(answer) is None


def test_oversized_numeric_input_is_rejected() -> None:
    assert verifier.normalize_answer("9" * 4097) is None


def test_comparison_rejects_negative_absolute_tolerance() -> None:
    with pytest.raises(ValueError, match="nonnegative"):
        verifier.answers_equal(
            Fraction(1), Fraction(1), absolute_tolerance=Fraction(-1)
        )
