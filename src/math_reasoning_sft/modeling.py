"""Base model and tokenizer loading utilities for CPU, CUDA, and 4-bit QLoRA."""

from __future__ import annotations

import re
from typing import Any


def resolve_device_and_dtype(
    torch_module: Any,
    *,
    use_cpu: bool = False,
) -> tuple[bool, Any, str | None]:
    """Determine CUDA usage, compute dtype, and device_map for model loading."""
    use_cuda = not use_cpu and torch_module.cuda.is_available()
    if not use_cuda:
        return False, torch_module.float32, None
    torch_dtype = (
        torch_module.bfloat16 if torch_module.cuda.is_bf16_supported() else torch_module.float16
    )
    return True, torch_dtype, "auto"


def build_dtype_kwarg(transformers_module: Any, torch_dtype: Any) -> dict[str, Any]:
    """Return ``dtype`` for Transformers >=4.56/v5 or ``torch_dtype`` for older releases."""
    version_str = str(getattr(transformers_module, "__version__", "0.0"))
    match = re.match(r"^(\d+)\.(\d+)", version_str)
    if match and (int(match.group(1)), int(match.group(2))) >= (4, 56):
        return {"dtype": torch_dtype}
    return {"torch_dtype": torch_dtype}


def setup_model_and_tokenizer(
    model_name_or_path: str,
    *,
    load_in_4bit: bool = False,
    use_cpu: bool = False,
) -> tuple[Any, Any]:
    """Load and configure a causal LM and tokenizer for SFT/QLoRA training or evaluation."""
    try:
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    except ImportError as exc:
        raise RuntimeError(
            "Model dependencies are missing. Install them with: pip install -e '.[train]'"
        ) from exc

    print(f"Loading tokenizer for {model_name_or_path}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_cuda, torch_dtype, device_map = resolve_device_and_dtype(torch, use_cpu=use_cpu)
    bnb_config = None
    if use_cuda and load_in_4bit:
        print("Configuring 4-bit BitsAndBytes NF4 quantization (QLoRA)...")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch_dtype,
        )

    print(f"Loading model {model_name_or_path} (cuda={use_cuda}, dtype={torch_dtype})...")
    model_kwargs: dict[str, Any] = {
        "device_map": device_map,
        **build_dtype_kwarg(transformers, torch_dtype),
        "trust_remote_code": True,
    }
    if bnb_config is not None:
        model_kwargs["quantization_config"] = bnb_config

    model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **model_kwargs)
    if use_cuda:
        model.config.use_cache = False

    return model, tokenizer
