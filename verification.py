"""Lightweight PRM-free symbolic parsing, numeric consistency, and grading."""

from dataclasses import dataclass
import math
import re
from typing import Any, Optional, Tuple


@dataclass(frozen=True)
class VerificationResult:
    """Immutable outcome of runtime trace verification or offline grading."""

    extracted_answer: Optional[str]
    parse_ok: bool
    numeric_consistent: bool
    is_valid: bool
    is_correct: Optional[bool] = None


def _extract_last_boxed(text: str) -> Optional[str]:
    """Extract the content of the last balanced '\\boxed{...}' expression."""
    marker = "\\boxed{"
    idx = text.rfind(marker)
    if idx == -1:
        return None
    start = idx + len(marker)
    depth = 1
    pos = start
    while pos < len(text) and depth > 0:
        if text[pos] == "{":
            depth += 1
        elif text[pos] == "}":
            depth -= 1
        pos += 1
    return text[start : pos - 1].strip() if depth == 0 else None


def extract_final_answer(text: str, dataset: str = "math") -> Optional[str]:
    """Extract a candidate final answer from a generated CoT trace.

    Args:
        text: Generated reasoning and answer text.
        dataset: Dataset label ('gsm8k' or 'math') to prioritize delimiters.

    Returns:
        Extracted answer string, or None when no explicit answer cue exists.
    """
    boxed = _extract_last_boxed(text)
    if boxed is not None:
        return boxed.replace(",", "").strip()
    if dataset == "gsm8k" and "####" in text:
        return text.split("####")[-1].splitlines()[0].replace(",", "").strip()
    cues = re.findall(
        r"(?:final answer is|the answer is|answer:)\s*([^\n\.]+)",
        text,
        flags=re.IGNORECASE,
    )
    for raw in reversed(cues):
        candidate = raw.strip().strip("*$ ").replace(",", "").rstrip(".")
        if candidate and not candidate.endswith(":") and re.search(r"\d", candidate):
            return candidate
    return None


def _parse_with_math_verify(expr_str: str) -> Tuple[bool, Optional[Any]]:
    """Try parsing via math_verify when installed in the environment."""
    try:
        from math_verify import parse

        parsed = parse(expr_str)
        return (bool(parsed), parsed)
    except Exception:
        return (False, None)


def _parse_with_sympy(expr_str: str) -> Tuple[bool, Optional[Any]]:
    """Fallback symbolic parsing via SymPy after light LaTeX cleanup."""
    try:
        import sympy as sp

        cleaned = expr_str.replace("^", "**").replace("\\left", "").replace("\\right", "")
        cleaned = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", cleaned)
        cleaned = cleaned.strip().strip("$").replace(",", "")
        if not cleaned:
            return (False, None)
        return (True, sp.sympify(cleaned))
    except Exception:
        return (False, None)


def check_symbolic_validity(ans_text: Optional[str]) -> Tuple[bool, Optional[Any]]:
    """Verify whether a candidate answer parses as a valid math expression.

    Args:
        ans_text: Raw extracted answer string.

    Returns:
        Tuple of (parse_ok, parsed_object_or_None).
    """
    if not ans_text or not ans_text.strip():
        return (False, None)
    ok, parsed = _parse_with_math_verify(ans_text)
    if ok:
        return (True, parsed)
    return _parse_with_sympy(ans_text)


def _to_float_or_none(value: Any) -> Optional[float]:
    """Convert a parsed expression or string to a finite float if possible."""
    if value is None:
        return None
    try:
        num = float(value)
        return num if math.isfinite(num) else None
    except Exception:
        return None


def check_numeric_consistency(trace_text: str, parsed_ans: Any) -> bool:
    """Check whether the final numeric equality in a trace matches the answer.

    Returns True when no numeric equality cue exists or when the answer is
    non-numeric symbolic, avoiding false rejections on algebraic proofs.
    """
    target = _to_float_or_none(parsed_ans)
    if target is None:
        return True
    matches = re.findall(r"=\s*([-+]?\d+(?:,\d{3})*(?:\.\d+)?)", trace_text)
    if not matches:
        return True
    last_val = _to_float_or_none(matches[-1].replace(",", ""))
    if last_val is None:
        return True
    return math.isclose(last_val, target, rel_tol=1e-4, abs_tol=1e-4)


def verify_trace(trace_text: str, dataset: str = "math") -> VerificationResult:
    """Run PRM-free runtime verification on a generated trace (no ground truth).

    Args:
        trace_text: Generated CoT text.
        dataset: Dataset name ('gsm8k' or 'math').

    Returns:
        VerificationResult used by the controller to gate early exit.
    """
    ans = extract_final_answer(trace_text, dataset=dataset)
    if ans is None:
        return VerificationResult(None, False, False, False, None)
    parse_ok, parsed = check_symbolic_validity(ans)
    # Fall back to the raw string if math_verify returned a non-scalar container.
    numeric_target = parsed if _to_float_or_none(parsed) is not None else ans
    consistent = check_numeric_consistency(trace_text, numeric_target) if parse_ok else False
    return VerificationResult(
        extracted_answer=ans,
        parse_ok=parse_ok,
        numeric_consistent=consistent,
        is_valid=(parse_ok and consistent),
        is_correct=None,
    )


def _normalize_str_answer(text: str) -> str:
    """Normalize plain answer strings for exact fallback grading."""
    return re.sub(r"\s+", "", text.strip().strip("$").replace(",", "").lower())


def grade_answer(extracted: Optional[str], ground_truth: str) -> bool:
    """Deterministically grade an extracted answer against ground truth.

    Args:
        extracted: Candidate final answer extracted from a model rollout.
        ground_truth: Reference benchmark solution string.

    Returns:
        True if symbolically or numerically equivalent, else False.
    """
    if extracted is None:
        return False
    if _normalize_str_answer(extracted) == _normalize_str_answer(ground_truth):
        return True
    ok_pred, pred = check_symbolic_validity(extracted)
    ok_gold, gold = check_symbolic_validity(ground_truth)
    if not (ok_pred and ok_gold):
        return False
    try:
        from math_verify import verify

        return bool(verify(gold, pred))
    except Exception:
        pass
    try:
        import sympy as sp

        return bool(sp.simplify(pred - gold) == 0)
    except Exception:
        return False
