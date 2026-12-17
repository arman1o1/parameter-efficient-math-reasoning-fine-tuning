"""Tests for evaluation scoring, summary aggregation, and CLI argument parsers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from math_reasoning_sft.evaluate import (
    extract_qa_messages,
    score_prediction,
    summarize_evaluation,
)
from math_reasoning_sft.evaluate import (
    parse_args as parse_eval_args,
)
from math_reasoning_sft.merge_peft import main as merge_main
from math_reasoning_sft.merge_peft import parse_args as parse_merge_args
from math_reasoning_sft.modeling import build_dtype_kwarg
from math_reasoning_sft.train import _build_sft_config, _format_training_example
from math_reasoning_sft.train import parse_args as parse_train_args


def test_score_prediction_and_summarize_evaluation() -> None:
    good = score_prediction(
        "What is 1000 + 234?",
        "1000 + 234 = 1234\n#### 1,234",
        r"Adding gives \boxed{1,234}.",
    )
    bad = score_prediction(
        "What is 5 + 5?",
        "#### 10",
        "I think the answer is #### 11",
    )

    assert good["correct"] is True
    assert good["pred_answer"] == pytest.approx(1234.0)
    assert bad["correct"] is False

    summary = summarize_evaluation([good, bad])
    assert summary == {"total_samples": 2, "correct": 1, "accuracy": pytest.approx(0.5)}
    assert summarize_evaluation([]) == {"total_samples": 0, "correct": 0, "accuracy": 0.0}


def test_cli_parsers_support_both_kebab_and_snake_case_flags() -> None:
    train_args = parse_train_args(
        ["--model_name", "Qwen/Qwen2.5-0.5B", "--max-steps", "5", "--use_cpu", "--load-in-4bit"]
    )
    assert train_args.model_name == "Qwen/Qwen2.5-0.5B"
    assert train_args.max_steps == 5
    assert train_args.use_cpu is True
    assert train_args.load_in_4bit is True

    eval_args = parse_eval_args(
        ["--model-name", "my/model", "--adapter_path", "./adapter", "--limit", "10", "--use-cpu"]
    )
    assert eval_args.model_name == "my/model"
    assert eval_args.adapter_path == "./adapter"
    assert eval_args.limit == 10
    assert eval_args.use_cpu is True

    merge_args = parse_merge_args(
        [
            "--base_model",
            "Qwen/Qwen2.5-7B",
            "--adapter-path",
            "./adapter",
            "--output_path",
            "./merged",
            "--use-cpu",
        ]
    )
    assert merge_args.base_model == "Qwen/Qwen2.5-7B"
    assert merge_args.adapter_path == Path("./adapter")
    assert merge_args.output_path == Path("./merged")
    assert merge_args.use_cpu is True


def test_merge_cli_fails_fast_on_missing_adapter_dir(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist"
    out = tmp_path / "out"
    with pytest.raises(FileNotFoundError, match="does not exist"):
        merge_main(["--adapter-path", str(missing), "--output-path", str(out)])


def test_extract_qa_messages_requires_both_roles() -> None:
    messages = [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "2+3?"},
        {"role": "assistant", "content": "#### 5"},
    ]
    assert extract_qa_messages(messages) == ("2+3?", "#### 5")

    with pytest.raises(ValueError, match="user"):
        extract_qa_messages([{"role": "user", "content": "2+3?"}])


def test_build_dtype_kwarg_adapts_to_transformers_version() -> None:
    assert build_dtype_kwarg(SimpleNamespace(__version__="4.46.3"), "f16") == {"torch_dtype": "f16"}
    assert build_dtype_kwarg(SimpleNamespace(__version__="4.56.0"), "bf16") == {"dtype": "bf16"}
    assert build_dtype_kwarg(SimpleNamespace(__version__="5.0.0"), "f32") == {"dtype": "f32"}


def test_format_training_example_appends_eos_for_base_models() -> None:
    messages = [
        {"role": "user", "content": "1+1?"},
        {"role": "assistant", "content": "#### 2"},
    ]
    base_tok = SimpleNamespace(chat_template=None, eos_token="<|endoftext|>")
    assert _format_training_example(base_tok, messages).endswith("<|endoftext|>")

    chat_tok = SimpleNamespace(
        chat_template="{{ messages }}",
        eos_token="<|im_end|>",
        apply_chat_template=lambda msgs, tokenize, add_generation_prompt: "TEMPLATED",
    )
    assert _format_training_example(chat_tok, messages) == "TEMPLATED"


def test_build_sft_config_handles_v4_and_v5_fields(tmp_path: Path) -> None:
    args = parse_train_args(["--output-dir", str(tmp_path), "--max-length", "256", "--use-cpu"])

    @dataclass
    class V4Config:
        output_dir: str
        learning_rate: float
        lr_scheduler_type: str
        warmup_ratio: float
        per_device_train_batch_size: int
        gradient_accumulation_steps: int
        num_train_epochs: int
        max_steps: int
        weight_decay: float
        logging_dir: str
        logging_steps: int
        eval_strategy: str
        save_strategy: str
        save_steps: int
        fp16: bool
        bf16: bool
        use_cpu: bool
        packing: bool
        max_length: int
        report_to: str
        remove_unused_columns: bool

    v4_cfg = _build_sft_config(V4Config, args, use_cuda=False, use_bf16=False)
    assert v4_cfg.warmup_ratio == pytest.approx(0.03)
    assert v4_cfg.logging_dir == str(tmp_path / "logs")
    assert v4_cfg.max_length == 256

    @dataclass
    class V5Config:
        output_dir: str
        learning_rate: float
        lr_scheduler_type: str
        warmup_steps: float
        per_device_train_batch_size: int
        gradient_accumulation_steps: int
        num_train_epochs: int
        max_steps: int
        weight_decay: float
        logging_steps: int
        eval_strategy: str
        save_strategy: str
        save_steps: int
        fp16: bool
        bf16: bool
        use_cpu: bool
        packing: bool
        max_seq_length: int
        report_to: str
        remove_unused_columns: bool

    env: dict[str, str] = {}
    v5_cfg: Any = _build_sft_config(V5Config, args, use_cuda=False, use_bf16=False, environ=env)
    assert v5_cfg.warmup_steps == pytest.approx(0.03)
    assert v5_cfg.max_seq_length == 256
    assert env["TENSORBOARD_LOGGING_DIR"] == str(tmp_path / "logs")
