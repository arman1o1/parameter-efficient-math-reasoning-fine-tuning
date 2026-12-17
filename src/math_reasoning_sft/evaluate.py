"""Evaluation helpers and CLI for measuring math reasoning accuracy."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from math_reasoning_sft.answers import answers_match, extract_numerical_answer
from math_reasoning_sft.data import format_messages_for_model, load_and_prepare_dataset
from math_reasoning_sft.modeling import setup_model_and_tokenizer


def extract_qa_messages(messages: Sequence[dict[str, str]]) -> tuple[str, str]:
    """Extract the first user prompt and assistant reference from a conversation."""
    user_msg = next((m["content"] for m in messages if m.get("role") == "user"), None)
    assistant_msg = next((m["content"] for m in messages if m.get("role") == "assistant"), None)
    if user_msg is None or assistant_msg is None:
        raise ValueError("Conversation example must contain both 'user' and 'assistant' messages.")
    return user_msg, assistant_msg


def generate_math_response(
    model: Any,
    tokenizer: Any,
    torch_module: Any,
    user_msg: str,
    *,
    max_new_tokens: int = 256,
) -> str:
    """Generate a greedy completion for a single math reasoning prompt."""
    formatted_prompt = format_messages_for_model(
        tokenizer,
        [{"role": "user", "content": user_msg}],
        add_generation_prompt=True,
    )
    inputs = tokenizer(formatted_prompt, return_tensors="pt").to(model.device)

    with torch_module.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            do_sample=False,
        )

    gen_ids = outputs[0][inputs.input_ids.shape[1] :]
    return str(tokenizer.decode(gen_ids, skip_special_tokens=True))


def score_prediction(problem: str, ground_truth_raw: str, generated_raw: str) -> dict[str, Any]:
    """Extract and compare predicted vs. ground-truth numerical answers for one sample."""
    pred_ans = extract_numerical_answer(generated_raw)
    true_ans = extract_numerical_answer(ground_truth_raw)
    is_correct = answers_match(pred_ans, true_ans)
    return {
        "problem": problem,
        "ground_truth_raw": ground_truth_raw,
        "generated_raw": generated_raw,
        "pred_answer": pred_ans,
        "true_answer": true_ans,
        "correct": is_correct,
    }


def summarize_evaluation(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-sample math evaluation records into summary metrics."""
    total = len(results)
    correct = sum(1 for item in results if item["correct"])
    accuracy = correct / total if total > 0 else 0.0
    return {
        "total_samples": total,
        "correct": correct,
        "accuracy": accuracy,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for math reasoning evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate Math Reasoning Model Accuracy")
    parser.add_argument(
        "--model-name",
        "--model_name",
        type=str,
        default="Qwen/Qwen2.5-1.5B",
        help="Base model identifier on Hugging Face Hub or local path.",
    )
    parser.add_argument(
        "--adapter-path",
        "--adapter_path",
        type=str,
        default=None,
        help="Path to LoRA adapter weights (optional).",
    )
    parser.add_argument(
        "--dataset-path",
        "--dataset_path",
        type=str,
        default=None,
        help="Path to local curated JSONL dataset (defaults to GSM8K test split).",
    )
    parser.add_argument(
        "--use-cpu", "--use_cpu", action="store_true", help="Force CPU execution mode."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=-1,
        help="Limit number of items to evaluate (-1 evaluates full split).",
    )
    parser.add_argument(
        "--max-new-tokens",
        "--max_new_tokens",
        type=int,
        default=256,
        help="Maximum tokens to generate per question.",
    )
    parser.add_argument(
        "--output-file",
        "--output_file",
        type=Path,
        default=Path("evaluation_results.json"),
        help="Path to save JSON evaluation results.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for evaluating a base or LoRA-tuned model on math reasoning."""
    args = parse_args(argv)

    try:
        import torch
        from peft import PeftModel
        from tqdm import tqdm
    except ImportError as exc:
        raise RuntimeError(
            "Evaluation dependencies are missing. Install them with: pip install -e '.[train]'"
        ) from exc

    model, tokenizer = setup_model_and_tokenizer(
        args.model_name,
        load_in_4bit=False,
        use_cpu=args.use_cpu,
    )

    if args.adapter_path:
        print(f"Loading LoRA adapter weights from {args.adapter_path}...")
        model = PeftModel.from_pretrained(model, args.adapter_path)

    model.eval()
    tokenizer.padding_side = "left"

    eval_dataset = load_and_prepare_dataset(args.dataset_path, split="test")
    if args.limit > 0:
        print(f"Limiting evaluation to {args.limit} samples...")
        eval_dataset = eval_dataset.select(range(min(len(eval_dataset), args.limit)))

    print(f"Starting evaluation on {len(eval_dataset)} samples...")
    results: list[dict[str, Any]] = []

    for item in tqdm(eval_dataset):
        user_msg, assistant_msg = extract_qa_messages(item["messages"])
        gen_text = generate_math_response(
            model,
            tokenizer,
            torch,
            user_msg,
            max_new_tokens=args.max_new_tokens,
        )
        results.append(score_prediction(user_msg, assistant_msg, gen_text))

    summary = summarize_evaluation(results)
    print("\nEvaluation Results:")
    print(f"Total Samples: {summary['total_samples']}")
    print(f"Correct: {summary['correct']}")
    print(f"Accuracy: {summary['accuracy'] * 100:.2f}%")

    output_data = {
        "metadata": {
            "model_name": args.model_name,
            "adapter_path": args.adapter_path,
            **summary,
        },
        "results": results,
    }
    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    args.output_file.write_text(
        json.dumps(output_data, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    print(f"Detailed results saved to {args.output_file}")


if __name__ == "__main__":
    main()
