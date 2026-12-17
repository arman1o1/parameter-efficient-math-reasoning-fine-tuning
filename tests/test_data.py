"""Tests for dataset normalization, JSONL loading, and chat-template formatting."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from math_reasoning_sft.data import (
    format_messages_for_model,
    load_jsonl_records,
    normalize_example,
)


def test_normalize_example_supports_all_three_schemas() -> None:
    msgs = [
        {"role": "user", "content": "2+2?"},
        {"role": "assistant", "content": "#### 4"},
    ]
    assert normalize_example({"messages": msgs}) == {"messages": msgs}

    gsm = normalize_example({"question": "3+5?", "answer": "#### 8"})
    assert gsm["messages"][0] == {"role": "user", "content": "3+5?"}
    assert gsm["messages"][1] == {"role": "assistant", "content": "#### 8"}

    pc = normalize_example({"prompt": "9-4?", "completion": "#### 5"})
    assert pc["messages"][0] == {"role": "user", "content": "9-4?"}
    assert pc["messages"][1] == {"role": "assistant", "content": "#### 5"}


def test_normalize_example_rejects_invalid_schemas() -> None:
    with pytest.raises(ValueError, match="Unrecognized data schema"):
        normalize_example({"foo": "bar"})
    with pytest.raises(ValueError, match="non-empty list"):
        normalize_example({"messages": []})


def test_load_jsonl_records_skips_blank_lines_and_reports_bad_json(tmp_path: Path) -> None:
    valid_file = tmp_path / "valid.jsonl"
    valid_file.write_text(
        '{"question": "1+1?", "answer": "#### 2"}\n\n{"question": "2+2?", "answer": "#### 4"}\n',
        encoding="utf-8",
    )
    records = load_jsonl_records(valid_file)
    assert len(records) == 2
    assert records[1]["answer"] == "#### 4"

    bad_file = tmp_path / "bad.jsonl"
    bad_file.write_text('{"ok": 1}\n{not-json}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 2"):
        load_jsonl_records(bad_file)


def test_format_messages_for_model_uses_template_or_base_model_fallback() -> None:
    messages = [{"role": "user", "content": "What is 6 * 7?"}]

    base_tokenizer = SimpleNamespace(chat_template=None)
    fallback = format_messages_for_model(base_tokenizer, messages, add_generation_prompt=True)
    assert fallback == "User: What is 6 * 7?\n\nAssistant:"

    chat_tokenizer = SimpleNamespace(
        chat_template="{{ messages }}",
        apply_chat_template=lambda msgs, tokenize, add_generation_prompt: (
            f"TEMPLATE:{len(msgs)}:{tokenize}:{add_generation_prompt}"
        ),
    )
    rendered = format_messages_for_model(chat_tokenizer, messages, add_generation_prompt=True)
    assert rendered == "TEMPLATE:1:False:True"
