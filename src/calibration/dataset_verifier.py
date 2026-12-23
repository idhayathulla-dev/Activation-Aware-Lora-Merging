"""
Phase H.1: Calibration Dataset Verification and Manifest Generation.

Loads the held-out calibration splits (128 examples per task = 384 total),
verifies strict disjointness against train, validation, and evaluation partitions,
and records deterministic sample IDs and SHA-256 fingerprints.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.dataset_loader import (
    load_task_dataset,
    verify_split_integrity,
    extract_canonical_input,
    compute_example_content_sha256,
)
from src.evaluation.evaluator import atomic_write_json


def verify_and_build_calibration_manifest(
    tasks: List[str] = ["boolq", "gsm8k", "arc_easy"],
    calib_count: int = 128,
    seed: int = 42,
    mode: str = "final",
    allow_synthetic: bool = False,
    require_real_huggingface_data: bool = True,
    use_mock: bool = False,
    output_path: Optional[Path] = None
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Any]]:
    """
    Loads and verifies held-out calibration splits for all tasks.
    Returns (calibration_datasets, calibration_manifest).
    """
    calibration_datasets: Dict[str, List[Dict[str, Any]]] = {}
    task_entries: Dict[str, Any] = {}
    total_examples = 0
    all_disjoint = True

    for t in tasks:
        splits, meta = load_task_dataset(
            task_name=t,
            calib_count=calib_count,
            seed=seed,
            use_mock=use_mock,
            mode=mode,
            allow_synthetic=allow_synthetic,
            require_real_huggingface_data=require_real_huggingface_data,
            metadata_save_dir=None
        )
        calib_exs = splits.get("calibration", [])
        if len(calib_exs) != calib_count:
            raise ValueError(
                f"Calibration split size mismatch for '{t}': expected {calib_count}, got {len(calib_exs)}"
            )

        integrity = verify_split_integrity(
            split_datasets=splits,
            task_name=t,
            dataset_name=meta["dataset_name"],
            dataset_config=meta.get("dataset_config")
        )
        if not integrity["integrity_passed"]:
            all_disjoint = False
            raise ValueError(f"Split integrity violation for '{t}': {integrity['violations']}")

        # Verify calibration vs evaluation & train canonical input disjointness explicitly
        calib_inputs = {extract_canonical_input(ex, t) for ex in calib_exs}
        eval_inputs = {extract_canonical_input(ex, t) for ex in splits.get("evaluation", [])}
        train_inputs = {extract_canonical_input(ex, t) for ex in splits.get("train", [])}

        calib_eval_overlap = len(calib_inputs & eval_inputs)
        calib_train_overlap = len(calib_inputs & train_inputs)
        if calib_eval_overlap > 0 or calib_train_overlap > 0:
            raise ValueError(
                f"Contamination detected in '{t}': calib∩eval={calib_eval_overlap}, calib∩train={calib_train_overlap}"
            )

        sample_ids = [str(ex.get("id", f"{t}_calib_{idx}")) for idx, ex in enumerate(calib_exs)]
        sample_hashes = [
            compute_example_content_sha256(ex, t, meta["dataset_name"], meta.get("dataset_config"))
            for ex in calib_exs
        ]

        calibration_datasets[t] = calib_exs
        total_examples += len(calib_exs)
        task_entries[t] = {
            "dataset_name": meta["dataset_name"],
            "dataset_config": meta.get("dataset_config"),
            "dataset_revision": meta["dataset_revision"],
            "preprocessing_version": meta["preprocessing_version"],
            "is_synthetic": meta["is_synthetic"],
            "seed": meta["seed"],
            "calibration_count": len(calib_exs),
            "split_sizes": meta["split_sizes"],
            "content_fingerprints": meta["content_fingerprints"],
            "calib_eval_overlap": calib_eval_overlap,
            "calib_train_overlap": calib_train_overlap,
            "integrity_passed": integrity["integrity_passed"],
            "sample_ids": sample_ids,
            "sample_sha256s": sample_hashes,
        }

    manifest = {
        "stage": "Stage H.1: Calibration Dataset Verification",
        "mode": mode,
        "seed": seed,
        "calib_count_per_task": calib_count,
        "total_calibration_examples": total_examples,
        "all_splits_disjoint": all_disjoint,
        "token_selection_policy": {
            "prompt_tokens_only": True,
            "exclude_padding_tokens": True,
            "include_generated_tokens": False,
            "include_ground_truth_labels": False,
            "max_seq_length": 512,
        },
        "tasks": task_entries,
    }

    if output_path is not None:
        atomic_write_json(output_path, manifest)

    return calibration_datasets, manifest
