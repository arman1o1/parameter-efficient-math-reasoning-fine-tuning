"""Numerical answer extraction and equivalence utilities for math reasoning."""

from __future__ import annotations

import math
import re

_NUMBER_BODY = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_GSM8K_RE = re.compile(rf"####\s*((?:-\s*[$€£]\s*|[$€£]\s*-?|-?){_NUMBER_BODY})\s*%?")
_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
_STANDALONE_NUMBER_RE = re.compile(rf"(?<![A-Za-z0-9_])((?:-?[$€£]|[$€£]-?|-?){_NUMBER_BODY})")
_STRIP_NUMERIC_TABLE = str.maketrans("", "", ",$€£")


def _parse_number(raw: str) -> float | None:
    """Convert a matched numeric string (possibly comma/currency-formatted) to a finite float."""
    cleaned = "".join(raw.translate(_STRIP_NUMERIC_TABLE).split())
    try:
        value = float(cleaned)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def extract_numerical_answer(text: str | None) -> float | None:
    """Extract the final numerical answer from a math reasoning completion.

    Extraction priority:
    1. Final GSM8K ``#### <number>`` marker (supporting commas, currency, and ``%``).
    2. Final LaTeX ``\\boxed{...}`` expression containing a number.
    3. Final standalone numerical value in the text (ignoring word-attached hyphens like ``step-2``).
    """
    if not text:
        return None

    gsm_matches = _GSM8K_RE.findall(text)
    if gsm_matches:
        parsed = _parse_number(gsm_matches[-1])
        if parsed is not None:
            return parsed

    boxed_matches = _BOXED_RE.findall(text)
    if boxed_matches:
        inner_numbers = _STANDALONE_NUMBER_RE.findall(boxed_matches[-1])
        if inner_numbers:
            parsed = _parse_number(inner_numbers[-1])
            if parsed is not None:
                return parsed

    numbers = _STANDALONE_NUMBER_RE.findall(text)
    if numbers:
        return _parse_number(numbers[-1])

    return None


def answers_match(
    pred: float | None,
    true: float | None,
    *,
    tol: float = 1e-2,
) -> bool:
    """Return True if both answers are present and within ``tol`` of each other."""
    if pred is None or true is None:
        return False
    return abs(pred - true) < tol
