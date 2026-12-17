"""Dataset loading, schema normalization, and chat-template formatting helpers."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

Message = dict[str, str]


def normalize_example(example: Mapping[str, Any]) -> dict[str, list[Message]]:
    """Normalize a raw dataset row into standard ``{"messages": [...]}`` format.

    Supports:
    - ``messages`` (already conversational)
    - ``question`` + ``answer`` (GSM8K schema)
    - ``prompt`` + ``completion`` (generic SFT schema)
    """
    if "messages" in example:
        messages = example["messages"]
        if not isinstance(messages, list) or not messages:
            raise ValueError("Example 'messages' field must be a non-empty list.")
        return {"messages": list(messages)}

    if "question" in example and "answer" in example:
        return {
            "messages": [
                {"role": "user", "content": str(example["question"])},
                {"role": "assistant", "content": str(example["answer"])},
            ]
        }

    if "prompt" in example and "completion" in example:
        return {
            "messages": [
                {"role": "user", "content": str(example["prompt"])},
                {"role": "assistant", "content": str(example["completion"])},
            ]
        }

    raise ValueError(f"Unrecognized data schema in example with keys: {sorted(example.keys())}")


def load_jsonl_records(file_path: str | Path) -> list[dict[str, Any]]:
    """Load non-empty JSON objects from a local JSONL file."""
    path = Path(file_path)
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                records.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
    return records


def format_messages_for_model(
    tokenizer: Any,
    messages: Sequence[Message],
    *,
    add_generation_prompt: bool = False,
) -> str:
    """Format chat messages with the tokenizer's template, falling back cleanly for base models."""
    chat_template = getattr(tokenizer, "chat_template", None)
    if chat_template:
        return str(
            tokenizer.apply_chat_template(
                list(messages),
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
            )
        )

    lines: list[str] = []
    for msg in messages:
        role = msg.get("role", "user").strip().capitalize()
        content = msg.get("content", "")
        lines.append(f"{role}: {content}")

    if add_generation_prompt:
        lines.append("Assistant:")

    return "\n\n".join(lines)


def load_and_prepare_dataset(
    file_path: str | Path | None = None,
    *,
    split: str = "train",
) -> Any:
    """Load a local JSONL dataset or Hugging Face GSM8K split and standardize to ``messages``."""
    try:
        from datasets import Dataset, load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Dataset dependencies are missing. Install them with: pip install -e '.[train]'"
        ) from exc

    path = Path(file_path) if file_path else None
    if path is not None and path.exists():
        print(f"Loading local dataset from {path}...")
        records = load_jsonl_records(path)
        dataset = Dataset.from_list(records)
    else:
        if path is not None:
            print(f"Dataset path '{path}' not found. Falling back to GSM8K ({split} split)...")
        else:
            print(f"Loading GSM8K dataset ({split} split) from Hugging Face...")
        dataset_dict = load_dataset("gsm8k", "main")
        if split not in dataset_dict:
            raise ValueError(
                f"Split '{split}' not found in GSM8K. Available splits: {list(dataset_dict.keys())}"
            )
        dataset = dataset_dict[split]

    return dataset.map(normalize_example, remove_columns=dataset.column_names)
