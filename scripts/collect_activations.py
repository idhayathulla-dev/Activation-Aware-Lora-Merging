#!/usr/bin/env python3
"""
CLI Entry Point: Stage H Calibration Activation Collection & Statistical Verification.

Example (Colab CUDA):
    python scripts/collect_activations.py \
        --adapters-dir /content/drive/MyDrive/activation_aware_lora_merging_artifacts/adapters \
        --output-dir /content/drive/MyDrive/activation_aware_lora_merging_artifacts/calibration \
        --device cuda \
        --torch-dtype float32 \
        --mode final \
        --resume
"""

import argparse
import sys
from pathlib import Path
import torch

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from src.calibration.dataset_verifier import verify_and_build_calibration_manifest
from src.calibration.activation_collector import run_activation_collection_pipeline


def parse_args():
    parser = argparse.ArgumentParser(description="Stage H: Calibration Activation Collection.")
    parser.add_argument("--models", nargs="+", default=["base", "boolq", "gsm8k", "arc_easy"])
    parser.add_argument("--tasks", nargs="+", default=["boolq", "gsm8k", "arc_easy"])
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--base-model-revision", type=str, default="7ae557604adf67be50417f59c2c2f167def9a775")
    parser.add_argument("--adapters-dir", type=str, default="artifacts/adapters")
    parser.add_argument("--output-dir", type=str, default="artifacts/calibration")
    parser.add_argument("--target-modules", nargs="+", default=["q_proj", "v_proj"])
    parser.add_argument("--calib-count", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-seq-length", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--torch-dtype", type=str, default="float32")
    parser.add_argument("--mode", type=str, default="final", choices=["final", "development"])
    parser.add_argument("--allow-synthetic", action="store_true")
    parser.add_argument("--prefer-mock", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--verify-datasets-only",
        action="store_true",
        help="Run Phase H.1 calibration dataset verification and write calibration_manifest.json only."
    )
    return parser.parse_args()


def main():
    args = parse_args()
    out_path = Path(args.output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if args.verify_datasets_only:
        _, manifest = verify_and_build_calibration_manifest(
            tasks=args.tasks,
            calib_count=args.calib_count,
            seed=args.seed,
            mode=args.mode,
            allow_synthetic=args.allow_synthetic,
            require_real_huggingface_data=(args.mode == "final" and not args.allow_synthetic),
            use_mock=args.prefer_mock,
            output_path=out_path / "calibration_manifest.json"
        )
        print(f"Calibration dataset verification PASSED: {manifest['total_calibration_examples']} examples across {args.tasks}.")
        return 0

    res = run_activation_collection_pipeline(
        models=args.models,
        tasks=args.tasks,
        base_model_name=args.base_model,
        base_model_revision=args.base_model_revision,
        adapters_dir=args.adapters_dir,
        output_dir=args.output_dir,
        target_modules=args.target_modules,
        calib_count=args.calib_count,
        batch_size=args.batch_size,
        max_seq_length=args.max_seq_length,
        seed=args.seed,
        device=args.device,
        torch_dtype=args.torch_dtype,
        prefer_mock=args.prefer_mock,
        mode=args.mode,
        allow_synthetic=args.allow_synthetic,
        require_real_huggingface_data=(args.mode == "final" and not args.allow_synthetic),
        limit=args.limit,
        resume=args.resume,
    )
    print(f"Stage H complete. Integrity audit passed: {res['integrity_audit']['audit_passed']}")
    return 0 if res["integrity_audit"]["audit_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
