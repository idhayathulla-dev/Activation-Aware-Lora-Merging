#!/usr/bin/env python3
"""
CLI Entry Point: Cross-Task Evaluation Pipeline.

Evaluates base model and all task-specific LoRA adapters across BoolQ, GSM8K, and ARC-Easy.
Saves predictions, cross-task matrix JSON/MD, and reproducibility manifests.

Example:
    python scripts/evaluate_cross_task.py \
        --adapters-dir artifacts/adapters \
        --output-dir artifacts/evaluation \
        --device cuda \
        --torch-dtype float32
"""

import argparse
import sys
from pathlib import Path
import yaml
import torch

# Ensure repository root is on sys.path
repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from src.evaluation.evaluator import run_cross_task_evaluation


def parse_args():
    parser = argparse.ArgumentParser(description="Cross-Task Benchmark Evaluation for LoRA Adapters.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["base", "boolq", "gsm8k", "arc_easy"],
        help="List of model variants to evaluate ('base', 'boolq', 'gsm8k', 'arc_easy')."
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["boolq", "gsm8k", "arc_easy"],
        help="List of benchmark tasks to evaluate ('boolq', 'gsm8k', 'arc_easy')."
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default="Qwen/Qwen2.5-0.5B-Instruct",
        help="Base model identifier or path."
    )
    parser.add_argument(
        "--adapters-dir",
        type=str,
        default="artifacts/adapters",
        help="Directory containing trained adapter checkpoints."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="artifacts/evaluation",
        help="Directory where evaluation matrices and predictions will be saved."
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Hardware execution device ('cuda' or 'cpu')."
    )
    parser.add_argument(
        "--torch-dtype",
        type=str,
        default="float32",
        help="Inference precision ('float32', 'bfloat16', 'float16')."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of evaluation examples per task."
    )
    parser.add_argument(
        "--prefer-mock",
        action="store_true",
        help="Run evaluation using lightweight offline mock models (for testing)."
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="final",
        choices=["final", "development"],
        help="Evaluation execution mode."
    )
    parser.add_argument(
        "--allow-synthetic",
        action="store_true",
        help="Allow synthetic fallback data (only permitted in development mode)."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional path to experiment configuration YAML."
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume interrupted evaluation by validating and skipping completed model-task pairs."
    )
    return parser.parse_args()


def main():
    args = parse_args()

    mode = args.mode
    allow_synthetic = args.allow_synthetic
    base_model = args.base_model
    base_model_revision = "main"
    require_real = True

    if args.config and Path(args.config).exists():
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        exp_cfg = cfg.get("experiment", {})
        mode = exp_cfg.get("mode", mode)
        allow_synthetic = exp_cfg.get("allow_synthetic", allow_synthetic)
        require_real = exp_cfg.get("require_real_huggingface_data", True)
        if "base_model" in cfg:
            if "name_or_path" in cfg["base_model"]:
                base_model = cfg["base_model"]["name_or_path"]
            if "revision" in cfg["base_model"]:
                base_model_revision = cfg["base_model"]["revision"]

    report = run_cross_task_evaluation(
        models=args.models,
        tasks=args.tasks,
        base_model_name=base_model,
        adapters_dir=args.adapters_dir,
        output_dir=args.output_dir,
        device=args.device,
        torch_dtype=args.torch_dtype,
        prefer_mock=args.prefer_mock,
        mode=mode,
        allow_synthetic=allow_synthetic,
        require_real_huggingface_data=require_real,
        limit=args.limit,
        resume=args.resume,
        base_model_revision=base_model_revision
    )

    print("Cross-task evaluation completed successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
