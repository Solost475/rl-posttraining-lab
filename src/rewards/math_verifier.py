"""MATH-500 符号数学验证器（基于平衡花括号 ``\\boxed{}`` 抽取与 HuggingFace ``math-verify``）。

设计原则：
1. 与项目 GSM8K 验证器保持完全一致的 5 类互斥结局：
   ``truncated`` > ``format_failure`` > ``parse_failure`` > ``incorrect`` / ``correct``。
2. 抽取阶段严格复用 ``rewards.verifier.extract_boxed_answer``（只取最后一个未转义
   ``\\boxed{}`` 内的平衡花括号内容），确保与训练/验证提示词协议完全一致。
3. 等价判定先做确定性轻量 LaTeX 规范化比对（覆盖文本答案如 ``\\text{Evelyn}`` 等），
   再调用 ``math_verify``（``latex2sympy2_extended`` + ``sympy``）做符号/数值等价校验，
   并设置严格超时防止病态模型输出拖死评测；绝不调用 Python ``eval()``。
"""

from __future__ import annotations

import logging
import re

from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify

from rewards.verifier import VerificationResult, extract_boxed_answer

# 抑制 math-verify 对模型非法 LaTeX 输出产生的大量噪声告警日志。
logging.getLogger("math_verify").setLevel(logging.ERROR)

_MAX_MATH_ANSWER_CHARS = 2048
_PARSE_TIMEOUT_SECONDS = 2
_VERIFY_TIMEOUT_SECONDS = 2

_EXTRACTION_CONFIG = [
    LatexExtractionConfig(),
    ExprExtractionConfig(),
]


def _strip_math_delimiters(text: str) -> str:
    value = text.strip()
    for left, right in ((r"\(", r"\)"), (r"\[", r"\]"), ("$$", "$$"), ("$", "$")):
        if (
            value.startswith(left)
            and value.endswith(right)
            and len(value) >= len(left) + len(right)
        ):
            value = value[len(left) : -len(right)].strip()
            break
    return value


def _unwrap_outer_text(text: str) -> str:
    match = re.fullmatch(
        r"\\(?:text|textrm|mathrm|textbf|mathbf|mbox)\s*\{([^{}]*)\}", text.strip()
    )
    return match.group(1).strip() if match else text.strip()


def canonicalize_latex_string(text: str) -> str:
    """轻量、保语义的 LaTeX 字符串规范化，用于快速精确匹配与文本答案比对。"""
    s = _strip_math_delimiters(text)
    s = s.replace("−", "-").replace("–", "-")
    s = s.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
    s = s.replace(r"\left", "").replace(r"\right", "")
    s = s.replace(r"\!", "").replace(r"\,", "").replace(r"\;", "").replace(r"\:", "")
    s = s.replace(r"\ ", " ").replace("~", " ")
    s = s.replace(r"\$", "$").replace(r"\%", "%")
    # 处理如 \frac12 -> \frac{1}{2} 的单字符缩写
    s = re.sub(r"\\frac\s*([0-9A-Za-z])\s*([0-9A-Za-z])", r"\\frac{\1}{\2}", s)
    # 处理 ^\circ / ^{\circ} 角度后缀统一
    s = re.sub(r"\^\s*\{\s*\\circ\s*\}", r"^\\circ", s)
    # 剥离末尾装饰性句号
    s = s.rstrip()
    if s.endswith(".") and not re.search(r"\d\.$", s):
        s = s[:-1].rstrip()
    unwrapped = _unwrap_outer_text(s)
    if unwrapped != s:
        s = unwrapped
    # 压缩多余空白；保留纯文本单词间单空格，去除标点旁空格
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"\s*([,=()\[\]{}+*/^_])\s*", r"\1", s)
    return s


def _strip_optional_unit_or_degree(text: str) -> str:
    """剥离答案末尾的纯角度符号或 ``\\text{...}`` 单位后缀，避免 ``45`` vs ``45^\\circ`` 误判。"""
    s = _strip_math_delimiters(text)
    s = re.sub(r"\s*\^\s*(?:\{\s*\\circ\s*\}|\\circ)\s*$", "", s)
    s = re.sub(r"\s*°\s*$", "", s)
    s = re.sub(r"\s*\\(?:text|mathrm|mbox)\s*\{[A-Za-z\s.%$]+\}\s*$", "", s)
    return s.strip()


def _parse_math_expr(raw: str) -> list[object]:
    """用 math-verify 在 ``$...$`` 数学环境中解析单个已抽取的答案字符串。"""
    cleaned = _strip_math_delimiters(raw)
    if not cleaned or len(cleaned) > _MAX_MATH_ANSWER_CHARS:
        return []
    # 统一 \dfrac/\tfrac 与常见 Unicode 负号，减少解析器边界失败。
    normalized = (
        cleaned.replace("−", "-")
        .replace("–", "-")
        .replace(r"\dfrac", r"\frac")
        .replace(r"\tfrac", r"\frac")
        .replace(r"\!", "")
    )
    try:
        parsed = parse(
            f"${normalized}$",
            extraction_config=_EXTRACTION_CONFIG,
            parsing_timeout=_PARSE_TIMEOUT_SECONDS,
            raise_on_error=False,
        )
        if parsed:
            return list(parsed)
    except Exception:  # noqa: BLE001
        return []
    # 若带外层 \text{} 单位导致整体解析失败，尝试剥离纯角度/文本单位后缀重试。
    stripped = _strip_optional_unit_or_degree(normalized)
    if stripped and stripped != normalized:
        try:
            parsed = parse(
                f"${stripped}$",
                extraction_config=_EXTRACTION_CONFIG,
                parsing_timeout=_PARSE_TIMEOUT_SECONDS,
                raise_on_error=False,
            )
            if parsed:
                return list(parsed)
        except Exception:  # noqa: BLE001
            return []
    return []


def _safe_verify(gold_parsed: list[object], pred_parsed: list[object]) -> bool:
    if not gold_parsed or not pred_parsed:
        return False
    try:
        return bool(
            verify(
                gold_parsed,
                pred_parsed,
                float_rounding=6,
                numeric_precision=15,
                strict=False,
                allow_set_relation_comp=False,
                timeout_seconds=_VERIFY_TIMEOUT_SECONDS,
                raise_on_error=False,
            )
        )
    except Exception:  # noqa: BLE001
        return False


def _is_plain_text_answer(text: str) -> bool:
    """判断是否为纯词/选项类参考答案（如 ``Evelyn``、``Thursday``、``(C)``）。"""
    canon = canonicalize_latex_string(text)
    if "\\" in canon:
        return False
    return bool(re.fullmatch(r"\(?[A-Za-z][A-Za-z\s'\-]*\)?", canon))


def verify_math_response(
    response: str,
    reference_answer: str,
    *,
    truncated: bool = False,
) -> VerificationResult:
    """对单条 MATH-500 模型回答执行互斥分级判定。"""
    if truncated:
        return VerificationResult(reward=0, outcome="truncated")

    if not isinstance(reference_answer, str) or not reference_answer.strip():
        raise ValueError("Reference answer must be a nonempty string")
    ref_raw = reference_answer.strip()

    extracted = extract_boxed_answer(response)
    if extracted is None:
        return VerificationResult(
            reward=0, outcome="format_failure", reference_answer=ref_raw
        )
    if len(extracted) > _MAX_MATH_ANSWER_CHARS:
        return VerificationResult(
            reward=0,
            outcome="parse_failure",
            extracted_answer=extracted[:128] + "...",
            reference_answer=ref_raw,
        )

    # 1) 轻量 LaTeX 规范化精确匹配（含纯文本大小写无关比对）。
    canon_ref = canonicalize_latex_string(ref_raw)
    canon_pred = canonicalize_latex_string(extracted)
    if canon_pred == canon_ref or (
        _is_plain_text_answer(ref_raw)
        and _is_plain_text_answer(extracted)
        and canon_pred.casefold() == canon_ref.casefold()
    ):
        return VerificationResult(
            reward=1,
            outcome="correct",
            extracted_answer=extracted,
            reference_answer=ref_raw,
        )

    # 纯文本答案若大小写无关仍不相等，直接判 incorrect，避免 SymPy 把单词拆成变量乘积！
    # 例如 "Bob" vs "oBb" 若交给 SymPy 会被当成 B*o*b == o*B*b 而误判正确。
    if _is_plain_text_answer(ref_raw) and len(canon_ref.strip("()")) >= 2:
        return VerificationResult(
            reward=0,
            outcome="incorrect",
            extracted_answer=extracted,
            reference_answer=ref_raw,
        )

    # 2) math-verify 符号与数值等价校验。
    gold_parsed = _parse_math_expr(ref_raw)
    pred_parsed = _parse_math_expr(extracted)

    if _safe_verify(gold_parsed, pred_parsed):
        return VerificationResult(
            reward=1,
            outcome="correct",
            extracted_answer=extracted,
            reference_answer=ref_raw,
        )

    # 3) 若参考或预测一方带角度/纯文本单位后缀（如 45^\circ vs 45），再做一次剥离后校验。
    ref_stripped = _strip_optional_unit_or_degree(ref_raw)
    pred_stripped = _strip_optional_unit_or_degree(extracted)
    if ref_stripped != _strip_math_delimiters(
        ref_raw
    ) or pred_stripped != _strip_math_delimiters(extracted):
        if canonicalize_latex_string(ref_stripped) == canonicalize_latex_string(
            pred_stripped
        ):
            return VerificationResult(
                reward=1,
                outcome="correct",
                extracted_answer=extracted,
                reference_answer=ref_raw,
            )
        gold_s = _parse_math_expr(ref_stripped)
        pred_s = _parse_math_expr(pred_stripped)
        if _safe_verify(gold_s, pred_s):
            return VerificationResult(
                reward=1,
                outcome="correct",
                extracted_answer=extracted,
                reference_answer=ref_raw,
            )

    if gold_parsed and not pred_parsed:
        return VerificationResult(
            reward=0,
            outcome="parse_failure",
            extracted_answer=extracted,
            reference_answer=ref_raw,
        )
    return VerificationResult(
        reward=0,
        outcome="incorrect",
        extracted_answer=extracted,
        reference_answer=ref_raw,
    )
