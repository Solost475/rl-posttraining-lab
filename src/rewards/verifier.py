import re
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Literal

import yaml

Outcome = Literal[
    "correct", "incorrect", "format_failure", "parse_failure", "truncated"
]


@dataclass(frozen=True)
class VerifierConfig:
    absolute_tolerance: Fraction


@dataclass(frozen=True)
class VerificationResult:
    reward: int
    outcome: Outcome
    extracted_answer: str | None = None
    reference_answer: str | None = None


def load_verifier_config(path: Path) -> VerifierConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    tolerance = Fraction(str(raw["absolute_tolerance"]))
    if tolerance < 0:
        raise ValueError("absolute_tolerance must be nonnegative")
    return VerifierConfig(absolute_tolerance=tolerance)


_MAX_NUMERIC_CHARACTERS = 4096
_MAX_EXPONENT = 1000
_NUMBER = re.compile(
    r"[+-]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]*)?|\.[0-9]+)"
    r"(?:[eE](?P<exponent>[+-]?[0-9]+))?"
)
_LATEX_FRACTION = re.compile(
    r"([+-]?)\s*\\(?:frac|dfrac|tfrac)\s*\{([^{}]+)\}\s*\{([^{}]+)\}"
)
_UNIT_SUFFIX = re.compile(
    r"(?:\\(?:text|mathrm)\{\s*([A-Za-z%$£€¥]+)\s*\}|([A-Za-z%$£€¥]+))\s*$"
)
_ALLOWED_UNITS = frozenset(
    {
        "%",
        "$",
        "£",
        "€",
        "¥",
        "usd",
        "eur",
        "gbp",
        "dollar",
        "dollars",
        "cent",
        "cents",
        "pound",
        "pounds",
        "euro",
        "euros",
        "yen",
        "kg",
        "kilogram",
        "kilograms",
        "g",
        "gram",
        "grams",
        "mg",
        "milligram",
        "milligrams",
        "cm",
        "centimeter",
        "centimeters",
        "m",
        "meter",
        "meters",
        "metre",
        "metres",
        "km",
        "kilometer",
        "kilometers",
        "mm",
        "millimeter",
        "millimeters",
        "s",
        "second",
        "seconds",
        "min",
        "minute",
        "minutes",
        "hr",
        "hour",
        "hours",
        "day",
        "days",
        "week",
        "weeks",
        "year",
        "years",
        "item",
        "items",
        "apple",
        "apples",
        "book",
        "books",
        "student",
        "students",
        "people",
        "ticket",
        "tickets",
    }
)


def _is_escaped(text: str, position: int) -> bool:
    preceding_slashes = 0
    position -= 1
    while position >= 0 and text[position] == "\\":
        preceding_slashes += 1
        position -= 1
    return preceding_slashes % 2 == 1


def extract_boxed_answer(response: str) -> str | None:
    """提取最后一个 boxed 的去首尾空白内容；缺失、空白或未闭合返回 None。"""
    last = None
    for match in re.finditer(r"\\boxed(?![A-Za-z])", response):
        if not _is_escaped(response, match.start()):
            last = match
    if last is None:
        return None
    opening = last.end()
    while opening < len(response) and response[opening].isspace():
        opening += 1
    if opening == len(response) or response[opening] != "{":
        return None

    # 只认最后一次命令；若它损坏，不能回退到前面可能过时的答案。
    depth = 1
    for index in range(opening + 1, len(response)):
        if response[index] not in "{}" or _is_escaped(response, index):
            continue
        depth += 1 if response[index] == "{" else -1
        if depth == 0:
            return response[opening + 1 : index].strip() or None
    return None


def extract_reference_answer(reference_solution: str) -> str | None:
    """提取最后一个 #### 后的去首尾空白答案；缺少有效答案返回 None。"""
    _, marker, answer = reference_solution.rpartition("####")
    return (answer.strip() or None) if marker else None


def _parse_scalar(text: str) -> Fraction | None:
    text = text.strip()
    match = _NUMBER.fullmatch(text)
    if match is None:
        return None
    exponent = match.group("exponent")
    # 即使文本很短，恶意超大指数也可能让 Fraction 构造巨型整数。
    if exponent is not None and abs(int(exponent)) > _MAX_EXPONENT:
        return None
    try:
        return Fraction(text.replace(",", ""))
    except (ValueError, ZeroDivisionError):
        return None


def normalize_answer(answer: str) -> Fraction | None:
    """统一为有理数；单位仅作装饰移除，不换算百分比，不执行表达式。"""
    if len(answer) > _MAX_NUMERIC_CHARACTERS:
        return None
    text = answer.strip().replace("−", "-").replace(r"\$", "$").replace(r"\%", "%")
    for left, right in ((r"\(", r"\)"), (r"\[", r"\]"), ("$$", "$$"), ("$", "$")):
        if (
            text.startswith(left)
            and text.endswith(right)
            and len(text) >= len(left) + len(right)
        ):
            text = text[len(left) : -len(right)].strip()
            break
    wrapper = re.fullmatch(r"\\(?:text|mathrm)\s*\{([^{}]*)\}", text)
    if wrapper:
        text = wrapper.group(1).strip()
    currency = re.match(r"^([+-]?)\s*[$£€¥]\s*", text)
    if currency:
        text = currency.group(1) + text[currency.end() :]

    # 仅剥离明确支持的单位，不把任意尾随文字或多答案直接删掉。
    suffix = _UNIT_SUFFIX.search(text)
    if suffix and (suffix.group(1) or suffix.group(2)).casefold() in _ALLOWED_UNITS:
        text = text[: suffix.start()].rstrip()
    fraction = _LATEX_FRACTION.fullmatch(text)
    if fraction:
        numerator = _parse_scalar(fraction.group(2))
        denominator = _parse_scalar(fraction.group(3))
        sign = -1 if fraction.group(1) == "-" else 1
    elif text.count("/") == 1:
        top, bottom = text.split("/")
        numerator, denominator, sign = _parse_scalar(top), _parse_scalar(bottom), 1
    else:
        return _parse_scalar(text)
    if numerator is None or denominator is None or denominator == 0:
        return None
    return sign * numerator / denominator


def answers_equal(
    prediction: Fraction, reference: Fraction, *, absolute_tolerance: Fraction
) -> bool:
    """用固定绝对容差比较两个有理数，不使用相对误差。"""
    if absolute_tolerance < 0:
        raise ValueError("absolute_tolerance must be nonnegative")
    return abs(prediction - reference) <= absolute_tolerance


def verify_response(
    response: str,
    reference_solution: str,
    *,
    config: VerifierConfig,
    truncated: bool = False,
) -> VerificationResult:
    """组织验证流程并记录失败类型，解析和比较规则由上面的接口提供。"""
    if truncated:
        return VerificationResult(reward=0, outcome="truncated")

    reference_answer = extract_reference_answer(reference_solution)
    if reference_answer is None:
        raise ValueError("Reference solution has no valid final answer")
    reference = normalize_answer(reference_answer)
    if reference is None:
        # 损坏的参考答案属于数据错误，不能算作模型答错。
        raise ValueError("Reference answer is not a valid number")

    extracted_answer = extract_boxed_answer(response)
    if extracted_answer is None:
        return VerificationResult(
            reward=0, outcome="format_failure", reference_answer=reference_answer
        )
    prediction = normalize_answer(extracted_answer)
    if prediction is None:
        return VerificationResult(
            reward=0,
            outcome="parse_failure",
            extracted_answer=extracted_answer,
            reference_answer=reference_answer,
        )
    correct = answers_equal(
        prediction, reference, absolute_tolerance=config.absolute_tolerance
    )
    return VerificationResult(
        reward=int(correct),
        outcome="correct" if correct else "incorrect",
        extracted_answer=extracted_answer,
        reference_answer=reference_answer,
    )
