# Parameter-Efficient Math Reasoning Fine-Tuning

[![CI](https://github.com/arman1o1/parameter-efficient-math-reasoning-fine-tuning/actions/workflows/ci.yml/badge.svg)](https://github.com/arman1o1/parameter-efficient-math-reasoning-fine-tuning/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)

A parameter-efficient supervised fine-tuning (SFT) pipeline for teaching base causal language models structured mathematical reasoning with QLoRA, BitsAndBytes 4-bit quantization, TRL `SFTTrainer`, periodic validation accuracy callbacks, and standalone LoRA weight merging.

## Project Structure

```text
parameter-efficient-math-reasoning-fine-tuning/
├── .github/workflows/ci.yml             # Ruff lint/format + pytest matrix (Python 3.10-3.12)
├── src/math_reasoning_sft/
│   ├── __init__.py                      # Public package exports
│   ├── answers.py                       # Numerical answer extraction (####, \boxed{}, fallback) & matching
│   ├── data.py                          # JSONL/GSM8K loading, schema normalization & chat-template fallback
│   ├── modeling.py                      # Base model & tokenizer setup (CPU/CUDA/4-bit NF4)
│   ├── train.py                         # SFT/QLoRA training CLI and MathEvalCallback
│   ├── evaluate.py                      # Evaluation CLI, scoring, and JSON result reporting
│   └── merge_peft.py                    # Standalone LoRA adapter merge CLI
├── tests/                               # CPU-only unit and CLI smoke tests
├── run_train.ps1                        # Windows PowerShell launcher for CPU debug & GPU production
├── LICENSE                              # MIT License
└── pyproject.toml                       # Package metadata, optional extras, and CLI entrypoints
```

## Installation

The core answer parser, schema normalizer, and prompt formatting utilities have zero external runtime dependencies.

```bash
# Core package + dev/test tools (CPU-only)
pip install -e ".[dev]"

# Full training, evaluation, and merging stack
pip install -e ".[train]"
```

## Usage

### Train (CLI or PowerShell)

```bash
# CPU debug run on GSM8K
math-sft-train --model-name Qwen/Qwen2.5-0.5B --output-dir ./results_cpu --max-steps 5 --batch-size 1 --grad-accum 1 --use-cpu

# GPU 4-bit QLoRA run
math-sft-train --model-name Qwen/Qwen2.5-7B --output-dir ./results_gpu --epochs 3 --batch-size 2 --grad-accum 8 --load-in-4bit
```

Or use the Windows PowerShell wrapper (pass `-DatasetPath` optionally to override default GSM8K):

```powershell
.\run_train.ps1 -Mode cpu-debug
.\run_train.ps1 -Mode gpu-production -DatasetPath .\data\curated_sft.jsonl
```

### Evaluate

By default, evaluation loads the GSM8K `test` split (or your local `--dataset-path` JSONL) and writes detailed predictions and summary metrics to `evaluation_results.json`:

```bash
math-sft-eval --model-name Qwen/Qwen2.5-0.5B --adapter-path ./results_cpu --limit 50 --use-cpu
```

### Merge LoRA Adapter into Base Weights

```bash
math-sft-merge --base-model Qwen/Qwen2.5-7B --adapter-path ./results_gpu --output-path ./results_gpu_merged
```

## Development & Testing

```bash
ruff check src tests
ruff format --check src tests
pytest -v
```

## License

MIT License. See [LICENSE](LICENSE) for details.
