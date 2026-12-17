"""CLI for merging a trained LoRA adapter into base model weights."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from math_reasoning_sft.modeling import build_dtype_kwarg, resolve_device_and_dtype


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for LoRA weight merging."""
    parser = argparse.ArgumentParser(description="Merge LoRA Adapters into Base Model")
    parser.add_argument(
        "--base-model",
        "--base_model",
        type=str,
        default="Qwen/Qwen2.5-1.5B",
        help="Path or Hugging Face ID of the base model.",
    )
    parser.add_argument(
        "--adapter-path",
        "--adapter_path",
        type=Path,
        required=True,
        help="Path to the trained PEFT adapter directory.",
    )
    parser.add_argument(
        "--output-path",
        "--output_path",
        type=Path,
        required=True,
        help="Output directory to save the merged standalone model.",
    )
    parser.add_argument(
        "--use-cpu",
        "--use_cpu",
        action="store_true",
        help="Force CPU float32 merge even if CUDA is available.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for merging PEFT LoRA weights into a base model."""
    args = parse_args(argv)

    if not args.adapter_path.exists():
        raise FileNotFoundError(f"Adapter directory '{args.adapter_path}' does not exist.")

    try:
        import torch
        import transformers
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Merge dependencies are missing. Install them with: pip install -e '.[train]'"
        ) from exc

    print(f"Loading tokenizer from base model: {args.base_model}...")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)

    use_cuda, torch_dtype, device_map = resolve_device_and_dtype(torch, use_cpu=args.use_cpu)

    print(f"Loading base model: {args.base_model} (cuda={use_cuda}, dtype={torch_dtype})...")
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        **build_dtype_kwarg(transformers, torch_dtype),
        device_map=device_map,
        trust_remote_code=True,
    )

    print(f"Loading PEFT adapter from: {args.adapter_path}...")
    model = PeftModel.from_pretrained(base_model, str(args.adapter_path))

    print("Merging PEFT adapter layers into base model...")
    merged_model = model.merge_and_unload()

    args.output_path.mkdir(parents=True, exist_ok=True)
    print(f"Saving merged model to {args.output_path}...")
    merged_model.save_pretrained(str(args.output_path))
    tokenizer.save_pretrained(str(args.output_path))
    print("Merged model saved successfully!")


if __name__ == "__main__":
    main()
