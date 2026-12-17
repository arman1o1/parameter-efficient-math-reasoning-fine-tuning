"""Tests for numerical answer extraction and matching."""

from __future__ import annotations

import pytest

from math_reasoning_sft.answers import answers_match, extract_numerical_answer


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Step 1: 1000 + 234 = 1234.\n#### 1,234", 1234.0),
        ("The final price is #### $42.50", 42.5),
        ("The net loss is #### -$42.50", -42.5),
        ("Discount rate: #### -18%", -18.0),
        ("Draft #### 10\nCorrection #### 25", 25.0),
        (r"Therefore the answer is \boxed{42} (verified in 3 steps).", 42.0),
        (r"First \boxed{10}, actually \boxed{-1,200.5}", -1200.5),
        (r"The balance is \boxed{-$1,200.5}.", -1200.5),
        ("See step-2 for details.", 2.0),
        ("The temperature dropped to -7.25 degrees.", -7.25),
        ("Values are 12, 34 and finally 1,000,000.", 1000000.0),
        ("Overflow value: " + "9" * 400, None),
        ("", None),
        (None, None),
        ("No numbers present here.", None),
    ],
)
def test_extract_numerical_answer(text: str | None, expected: float | None) -> None:
    result = extract_numerical_answer(text)
    if expected is None:
        assert result is None
    else:
        assert result == pytest.approx(expected)


def test_answers_match() -> None:
    assert answers_match(42.0, 42.005) is True
    assert answers_match(42.0, 42.05) is False
    assert answers_match(None, 42.0) is False
    assert answers_match(42.0, None) is False
