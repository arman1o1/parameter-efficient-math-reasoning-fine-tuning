"""SFT/QLoRA training CLI and periodic math validation callback."""

from __future__ import annotations

import argparse
import os
from collections.abc import MutableMapping, Sequence
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any

from math_reasoning_sft.data import format_messages_for_model, load_and_prepare_dataset
from math_reasoning_sft.evaluate import (
    extract_qa_messages,
    generate_math_response,
    score_prediction,
)
from math_reasoning_sft.modeling import setup_model_and_tokenizer


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for SFT/QLoRA training."""
    parser = argparse.ArgumentParser(
        description="Parameter-Efficient Math Reasoning Fine-Tuning Pipeline"
    )
    parser.add_argument(
        "--model-name",
        "--model_name",
        type=str,
        default="Qwen/Qwen2.5-1.5B",
        help="Base model identifier on Hugging Face Hub or local path.",
    )
    parser.add_argument(
        "--dataset-path",
        "--dataset_path",
        type=str,
        default=None,
        help="Path to local curated JSONL dataset (defaults to GSM8K train split).",
    )
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        type=Path,
        default=Path("./results"),
        help="Directory to save trained LoRA adapters and logs.",
    )
    parser.add_argument("--epochs", type=int, default=1, help="Number of training epochs.")
    parser.add_argument(
        "--max-steps",
        "--max_steps",
        type=int,
        default=-1,
        help="Max training steps (overrides epochs if > 0).",
    )
    parser.add_argument(
        "--batch-size", "--batch_size", type=int, default=2, help="Per-device batch size."
    )
    parser.add_argument(
        "--grad-accum",
        "--grad_accum",
        type=int,
        default=4,
        help="Gradient accumulation steps.",
    )
    parser.add_argument(
        "--learning-rate", "--learning_rate", type=float, default=2e-4, help="Learning rate."
    )
    parser.add_argument("--lora-r", "--lora_r", type=int, default=16, help="LoRA rank.")
    parser.add_argument(
        "--lora-alpha", "--lora_alpha", type=int, default=32, help="LoRA alpha scaling factor."
    )
    parser.add_argument(
        "--max-length", "--max_length", type=int, default=512, help="Max sequence length."
    )
    parser.add_argument(
        "--use-packing",
        "--use_packing",
        action="store_true",
        help="Enable sequence packing for SFTTrainer.",
    )
    parser.add_argument(
        "--use-cpu", "--use_cpu", action="store_true", help="Force CPU execution mode."
    )
    parser.add_argument(
        "--load-in-4bit",
        "--load_in_4bit",
        action="store_true",
        help="Enable bitsandbytes 4-bit NF4 quantization (QLoRA).",
    )
    parser.add_argument(
        "--eval-steps",
        "--eval_steps",
        type=int,
        default=10,
        help="Run math accuracy callback every N steps.",
    )
    parser.add_argument(
        "--eval-limit",
        "--eval_limit",
        type=int,
        default=10,
        help="Maximum validation samples evaluated per callback trigger.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args(argv)


def _build_math_eval_callback(
    eval_dataset: Any,
    tokenizer: Any,
    *,
    eval_limit: int = 20,
    eval_steps: int = 50,
) -> Any:
    """Create a Transformers TrainerCallback for periodic math validation accuracy."""
    import torch
    from transformers import TrainerCallback

    class MathEvalCallback(TrainerCallback):
        """Periodically evaluates exact numerical math accuracy on a validation subset."""

        def __init__(self) -> None:
            self.eval_dataset = eval_dataset
            self.tokenizer = tokenizer
            self.eval_limit = eval_limit
            self.eval_steps = eval_steps
            self.trainer: Any = None

        def on_step_end(
            self,
            args: Any,
            state: Any,
            control: Any,
            model: Any = None,
            **kwargs: Any,
        ) -> None:
            del args, control, kwargs
            if (
                model is None
                or self.eval_steps <= 0
                or state.global_step <= 0
                or state.global_step % self.eval_steps != 0
            ):
                return

            print(f"\n[MathEvalCallback] Running validation at step {state.global_step}...")
            was_training = model.training
            prev_padding_side = self.tokenizer.padding_side
            prev_use_cache = getattr(model.config, "use_cache", None)

            try:
                model.eval()
                self.tokenizer.padding_side = "left"
                if prev_use_cache is not None:
                    model.config.use_cache = True

                total = min(len(self.eval_dataset), max(0, self.eval_limit))
                eval_subset = self.eval_dataset.select(range(total))
                correct = 0

                for item in eval_subset:
                    user_msg, assistant_msg = extract_qa_messages(item["messages"])
                    gen_text = generate_math_response(model, self.tokenizer, torch, user_msg)
                    if score_prediction(user_msg, assistant_msg, gen_text)["correct"]:
                        correct += 1

                accuracy = correct / total if total > 0 else 0.0
                print(
                    f"[MathEvalCallback] Step {state.global_step}: "
                    f"Math Validation Accuracy = {accuracy * 100:.2f}% ({correct}/{total})"
                )
                if self.trainer is not None:
                    self.trainer.log({"eval_math_accuracy": accuracy})
            finally:
                self.tokenizer.padding_side = prev_padding_side
                if prev_use_cache is not None:
                    model.config.use_cache = prev_use_cache
                if was_training:
                    model.train()

    return MathEvalCallback()


def _format_training_example(tokenizer: Any, messages: Sequence[dict[str, str]]) -> str:
    """Format training messages and ensure an EOS boundary for base-model fallbacks."""
    text = format_messages_for_model(tokenizer, messages)
    eos_token = getattr(tokenizer, "eos_token", None)
    if not getattr(tokenizer, "chat_template", None) and eos_token and not text.endswith(eos_token):
        text = f"{text}{eos_token}"
    return text


def _build_sft_config(
    sft_config_cls: type[Any],
    args: argparse.Namespace,
    *,
    use_cuda: bool,
    use_bf16: bool,
    environ: MutableMapping[str, str] | None = None,
) -> Any:
    """Build an ``SFTConfig`` compatible with Transformers v4/v5 and TRL 0.14+/0.20+."""
    field_names = (
        {f.name for f in fields(sft_config_cls)} if is_dataclass(sft_config_cls) else set()
    )
    logging_dir = args.output_dir / "logs"

    config_kwargs: dict[str, Any] = {
        "output_dir": str(args.output_dir),
        "learning_rate": args.learning_rate,
        "lr_scheduler_type": "cosine",
        "per_device_train_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "num_train_epochs": args.epochs,
        "max_steps": args.max_steps,
        "weight_decay": 0.01,
        "logging_steps": 1,
        "eval_strategy": "no",
        "save_strategy": "steps",
        "save_steps": 20,
        "fp16": use_cuda and not use_bf16,
        "bf16": use_bf16,
        "use_cpu": args.use_cpu,
        "packing": args.use_packing,
        "report_to": "tensorboard",
        "remove_unused_columns": False,
    }

    if not field_names or "warmup_ratio" in field_names:
        config_kwargs["warmup_ratio"] = 0.03
    elif "warmup_steps" in field_names:
        config_kwargs["warmup_steps"] = 0.03

    if not field_names or "logging_dir" in field_names:
        config_kwargs["logging_dir"] = str(logging_dir)
    else:
        target_env = os.environ if environ is None else environ
        target_env.setdefault("TENSORBOARD_LOGGING_DIR", str(logging_dir))

    if not field_names or "max_length" in field_names:
        config_kwargs["max_length"] = args.max_length
    elif "max_seq_length" in field_names:
        config_kwargs["max_seq_length"] = args.max_length

    return sft_config_cls(**config_kwargs)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for SFT/QLoRA math reasoning training."""
    args = parse_args(argv)

    try:
        import torch
        from peft import LoraConfig, prepare_model_for_kbit_training
        from transformers import set_seed
        from trl import SFTConfig, SFTTrainer
    except ImportError as exc:
        raise RuntimeError(
            "Training dependencies are missing. Install them with: pip install -e '.[train]'"
        ) from exc

    set_seed(args.seed)

    use_cuda = not args.use_cpu and torch.cuda.is_available()
    load_in_4bit = args.load_in_4bit and use_cuda

    model, tokenizer = setup_model_and_tokenizer(
        args.model_name,
        load_in_4bit=load_in_4bit,
        use_cpu=args.use_cpu,
    )

    if load_in_4bit:
        model = prepare_model_for_kbit_training(model)

    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=[
            "q_proj",
            "v_proj",
            "k_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    full_dataset = load_and_prepare_dataset(args.dataset_path, split="train")
    if len(full_dataset) < 2:
        train_dataset = full_dataset
        eval_dataset = full_dataset
    else:
        dataset_split = full_dataset.train_test_split(test_size=0.1, seed=args.seed)
        train_dataset = dataset_split["train"]
        eval_dataset = dataset_split["test"]

    print(f"Training set size: {len(train_dataset)}, Validation set size: {len(eval_dataset)}")

    def formatting_prompts_func(example: dict[str, Any]) -> str:
        return _format_training_example(tokenizer, example["messages"])

    use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
    training_args = _build_sft_config(
        SFTConfig,
        args,
        use_cuda=use_cuda,
        use_bf16=use_bf16,
    )

    math_eval_callback = _build_math_eval_callback(
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        eval_limit=args.eval_limit,
        eval_steps=args.eval_steps,
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
        formatting_func=formatting_prompts_func,
        args=training_args,
        callbacks=[math_eval_callback],
    )
    math_eval_callback.trainer = trainer

    print("Starting SFT training...")
    trainer.train()

    print(f"Saving final adapter model to {args.output_dir}...")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    print("Training finished successfully!")


if __name__ == "__main__":
    main()
