"""Parameter-efficient math reasoning fine-tuning (SFT/QLoRA) package."""

from __future__ import annotations

from math_reasoning_sft.answers import answers_match, extract_numerical_answer
from math_reasoning_sft.data import (
    Message,
    format_messages_for_model,
    load_jsonl_records,
    normalize_example,
)
from math_reasoning_sft.evaluate import score_prediction, summarize_evaluation

__version__ = "0.2.0"

__all__ = [
    "Message",
    "__version__",
    "answers_match",
    "extract_numerical_answer",
    "format_messages_for_model",
    "load_jsonl_records",
    "normalize_example",
    "score_prediction",
    "summarize_evaluation",
]
