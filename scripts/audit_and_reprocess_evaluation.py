#!/usr/bin/env python3
"""
Stage G: Evaluation Integrity Audit and Raw Prediction Reprocessing Script.

Reads existing raw prediction JSON files (without modifying or overwriting them),
verifies dataset fingerprints, sample counts, prediction completeness, and model provenance,
and re-applies the frozen conservative deterministic answer extraction rules across all
model-task combinations.

Outputs corrected matrices, per-example prediction artifacts, integrity audit report,
and original-vs-corrected comparison report to a dedicated output directory.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from src.dataset_loader import PINNED_RESOLVED_COMMITS
from src.evaluation.answer_extractors import extract_prediction, compute_metric
from src.evaluation.evaluator import atomic_write_json, atomic_write_text, TASK_MAX_NEW_TOKENS


EXPECTED_COUNTS = {
    "boolq": 3270,
    "gsm8k": 1319,
    "arc_easy": 2376,
}

MODELS = ["base", "boolq", "gsm8k", "arc_easy"]
TASKS = ["boolq", "gsm8k", "arc_easy"]


def recover_base_model_revision(
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
    fallback_revision: str = "main"
) -> Dict[str, str]:
    """Recovers exact Hugging Face base model commit SHA from local HF cache if available."""
    cache_dir_name = "models--" + model_name.replace("/", "--")
    hf_cache = Path.home() / ".cache" / "huggingface" / "hub" / cache_dir_name
    refs_main = hf_cache / "refs" / "main"
    if refs_main.exists():
        sha = refs_main.read_text(encoding="utf-8").strip()
        if sha:
            return {"revision": sha, "source": "local_hf_cache_refs_main"}
    snapshots_dir = hf_cache / "snapshots"
    if snapshots_dir.exists():
        snaps = [p.name for p in snapshots_dir.iterdir() if p.is_dir()]
        if len(snaps) == 1:
            return {"revision": snaps[0], "source": "local_hf_cache_snapshot"}
    return {"revision": fallback_revision, "source": "configured_default"}


def audit_and_reprocess(
    eval_dir: Path,
    output_dir: Optional[Path] = None,
    adapter_verification_path: Optional[Path] = None
) -> Dict[str, Any]:
    """
    Audits evaluation integrity and reprocesses raw_generated_text with frozen extraction rules.
    Original files in eval_dir are NEVER modified.
    """
    pred_dir = eval_dir / "predictions"
    if output_dir is None:
        output_dir = eval_dir / "corrected"
    corr_pred_dir = output_dir / "predictions"
    corr_pred_dir.mkdir(parents=True, exist_ok=True)

    orig_matrix_path = eval_dir / "cross_task_matrix.json"
    orig_manifest_path = eval_dir / "reproducibility_manifest.json"
    progress_path = eval_dir / "progress.json"

    orig_matrix = json.loads(orig_matrix_path.read_text(encoding="utf-8")) if orig_matrix_path.exists() else {}
    orig_manifest = json.loads(orig_manifest_path.read_text(encoding="utf-8")) if orig_manifest_path.exists() else {}
    progress_data = json.loads(progress_path.read_text(encoding="utf-8")) if progress_path.exists() else {}

    adapter_verif = {}
    if adapter_verification_path and adapter_verification_path.exists():
        adapter_verif = json.loads(adapter_verification_path.read_text(encoding="utf-8"))

    recovered_rev = recover_base_model_revision("Qwen/Qwen2.5-0.5B-Instruct")

    # 1. Integrity Audit Checks
    integrity_checks: Dict[str, Any] = {
        "all_12_prediction_files_present": True,
        "all_sample_counts_match": True,
        "all_example_ids_unique": True,
        "all_fingerprints_consistent": True,
        "no_synthetic_data": True,
        "base_model_revision_recovered": recovered_rev,
        "dataset_commits_pinned": PINNED_RESOLVED_COMMITS,
        "adapter_checksums": {},
        "per_combination_audit": {},
        "violations": []
    }

    if adapter_verif.get("tasks"):
        for t, tinfo in adapter_verif["tasks"].items():
            integrity_checks["adapter_checksums"][t] = tinfo.get("adapter_sha256")

    # Extract reference task provenance from original manifest
    task_provenance = orig_manifest.get("task_provenance", {})

    corrected_matrix: Dict[str, Dict[str, float]] = {m: {} for m in MODELS}
    corrected_detailed: Dict[str, Dict[str, Any]] = {m: {} for m in MODELS}
    comparison_rows: List[Dict[str, Any]] = []

    for m in MODELS:
        for t in TASKS:
            pred_file = pred_dir / f"{m}_{t}_predictions.json"
            if not pred_file.exists():
                integrity_checks["all_12_prediction_files_present"] = False
                integrity_checks["violations"].append(f"Missing prediction file: {pred_file}")
                continue

            data = json.loads(pred_file.read_text(encoding="utf-8"))
            preds = data.get("predictions", [])
            expected_n = EXPECTED_COUNTS[t]

            # Count & uniqueness check
            count_ok = (len(preds) == expected_n and data.get("metrics", {}).get("total") == expected_n)
            ex_ids = [p.get("example_id") for p in preds]
            unique_ok = (len(set(ex_ids)) == len(ex_ids))
            if not count_ok:
                integrity_checks["all_sample_counts_match"] = False
                integrity_checks["violations"].append(f"{m}/{t}: count {len(preds)} != {expected_n}")
            if not unique_ok:
                integrity_checks["all_example_ids_unique"] = False
                integrity_checks["violations"].append(f"{m}/{t}: duplicate example_ids detected")

            # Fingerprint check against task_provenance and progress.json
            ref_fp = task_provenance.get(t, {}).get("content_fingerprint")
            file_fp = data.get("dataset_fingerprint")
            prog_fp = progress_data.get("tasks", {}).get(f"{m}__{t}", {}).get("dataset_fingerprint")
            fp_ok = True
            if ref_fp and file_fp and file_fp != ref_fp:
                fp_ok = False
            if ref_fp and prog_fp and prog_fp != ref_fp:
                fp_ok = False
            if not fp_ok:
                integrity_checks["all_fingerprints_consistent"] = False
                integrity_checks["violations"].append(f"{m}/{t}: dataset fingerprint mismatch")

            if data.get("model_metadata", {}).get("is_mock", False):
                integrity_checks["no_synthetic_data"] = False
                integrity_checks["violations"].append(f"{m}/{t}: mock model flag is True")

            integrity_checks["per_combination_audit"][f"{m}__{t}"] = {
                "count": len(preds),
                "expected_count": expected_n,
                "count_ok": count_ok,
                "unique_ids_ok": unique_ok,
                "fingerprint_ok": fp_ok,
                "dataset_fingerprint": ref_fp or file_fp or prog_fp
            }

            # Reprocess raw_generated_text with frozen extraction rules
            orig_metrics = data.get("metrics", {})
            orig_acc = float(orig_metrics.get("accuracy", 0.0))
            orig_correct = int(orig_metrics.get("correct", 0))
            orig_ext_rate = float(orig_metrics.get("extraction_rate", 0.0))

            new_preds = []
            new_correct = 0
            new_extracted = 0
            newly_extracted_count = 0
            changed_correctness_count = 0
            gained_correct = 0
            lost_correct = 0

            for p in preds:
                raw_gen = p.get("raw_generated_text", "")
                gt = p.get("ground_truth")
                old_ext = p.get("is_extracted", False)
                old_corr = bool(p.get("is_correct", False))

                ext_val = extract_prediction(raw_gen, t)
                is_ext = (ext_val is not None)
                is_corr = compute_metric(ext_val, gt, t)

                if is_ext:
                    new_extracted += 1
                if is_corr:
                    new_correct += 1
                if is_ext and not old_ext:
                    newly_extracted_count += 1
                if is_corr != old_corr:
                    changed_correctness_count += 1
                    if is_corr:
                        gained_correct += 1
                    else:
                        lost_correct += 1

                p_copy = dict(p)
                p_copy["extracted_prediction"] = ext_val
                p_copy["is_extracted"] = is_ext
                p_copy["is_correct"] = bool(is_corr)
                new_preds.append(p_copy)

            new_acc = round(new_correct / expected_n, 4)
            new_ext_rate = round(new_extracted / expected_n, 4)
            unresolved_count = expected_n - new_extracted

            corrected_matrix[m][t] = new_acc
            corrected_detailed[m][t] = {
                "accuracy": new_acc,
                "total": expected_n,
                "correct": new_correct,
                "extraction_rate": new_ext_rate,
                "unresolved_count": unresolved_count
            }

            comparison_rows.append({
                "model": m,
                "task": t,
                "total": expected_n,
                "original_accuracy": orig_acc,
                "corrected_accuracy": new_acc,
                "accuracy_delta_pp": round((new_acc - orig_acc) * 100, 2),
                "original_correct": orig_correct,
                "corrected_correct": new_correct,
                "original_extraction_rate": orig_ext_rate,
                "corrected_extraction_rate": new_ext_rate,
                "newly_extracted_count": newly_extracted_count,
                "changed_correctness_count": changed_correctness_count,
                "gained_correct": gained_correct,
                "lost_correct": lost_correct,
                "unresolved_count": unresolved_count
            })

            # Save corrected per-example prediction file atomically
            corr_payload = dict(data)
            corr_payload["dataset_fingerprint"] = ref_fp or file_fp or prog_fp
            corr_payload["base_model_revision"] = recovered_rev["revision"]
            corr_payload["extraction_protocol_version"] = "stage_g_1.0"
            corr_payload["metrics"] = {
                "accuracy": new_acc,
                "total": expected_n,
                "correct": new_correct,
                "extraction_rate": new_ext_rate,
                "unresolved_count": unresolved_count,
                "runtime_seconds": orig_metrics.get("runtime_seconds", 0.0)
            }
            corr_payload["predictions"] = new_preds
            atomic_write_json(corr_pred_dir / f"{m}_{t}_predictions.json", corr_payload)

    integrity_checks["audit_passed"] = (len(integrity_checks["violations"]) == 0)

    # Save corrected cross-task matrix MD & JSON
    md_lines = [
        "# Corrected Cross-Task Evaluation Matrix (Stage G)",
        "",
        f"**Base Model:** `Qwen/Qwen2.5-0.5B-Instruct` (`{recovered_rev['revision']}`)  ",
        f"**Extraction Protocol:** `stage_g_1.0` (Conservative Deterministic)  ",
        f"**Precision:** `float32` | **Device:** `cuda`  ",
        "",
        "| Model | BOOLQ | GSM8K | ARC-EASY |",
        "|---|---|---|---|"
    ]
    display_names = {
        "base": "Base",
        "boolq": "BOOLQ adapter",
        "gsm8k": "GSM8K adapter",
        "arc_easy": "ARC-EASY adapter"
    }
    for m in MODELS:
        b = corrected_matrix[m]["boolq"] * 100
        g = corrected_matrix[m]["gsm8k"] * 100
        a = corrected_matrix[m]["arc_easy"] * 100
        md_lines.append(f"| {display_names[m]} | {b:.2f}% | {g:.2f}% | {a:.2f}% |")

    md_text = "\n".join(md_lines) + "\n"
    atomic_write_text(output_dir / "corrected_cross_task_matrix.md", md_text)

    atomic_write_json(output_dir / "corrected_cross_task_matrix.json", {
        "base_model": "Qwen/Qwen2.5-0.5B-Instruct",
        "base_model_revision": recovered_rev["revision"],
        "extraction_protocol_version": "stage_g_1.0",
        "evaluation_matrix": corrected_matrix,
        "detailed_metrics": corrected_detailed,
        "task_metadata": task_provenance,
        "generation_config": orig_matrix.get("generation_config", {
            "do_sample": False,
            "temperature": 0.0,
            "task_max_new_tokens": TASK_MAX_NEW_TOKENS
        }),
        "reprocessed_timestamp": time.time()
    })

    # Save updated reproducibility manifest
    corr_manifest = dict(orig_manifest)
    corr_manifest["base_model"] = {
        "name": "Qwen/Qwen2.5-0.5B-Instruct",
        "revision": recovered_rev["revision"],
        "revision_source": recovered_rev["source"],
        "torch_dtype": "float32"
    }
    corr_manifest["extraction_protocol_version"] = "stage_g_1.0"
    corr_manifest["evaluation_matrix"] = corrected_matrix
    corr_manifest["adapter_checksums"] = integrity_checks["adapter_checksums"]
    atomic_write_json(output_dir / "reproducibility_manifest.json", corr_manifest)

    reprocessing_report = {
        "stage": "Stage G: Evaluation Integrity Audit and Baseline Finalization",
        "integrity_audit_passed": integrity_checks["audit_passed"],
        "comparisons": comparison_rows
    }
    atomic_write_json(output_dir / "stage_g_reprocessing_report.json", reprocessing_report)
    atomic_write_json(output_dir / "stage_g_integrity_audit.json", integrity_checks)

    return {
        "integrity": integrity_checks,
        "reprocessing": reprocessing_report,
        "corrected_matrix": corrected_matrix,
        "markdown": md_text
    }


def main():
    parser = argparse.ArgumentParser(description="Stage G: Audit and reprocess evaluation predictions.")
    parser.add_argument(
        "--eval-dir",
        type=str,
        default="../activation_aware_lora_merging_artifacts/evaluation",
        help="Directory containing original evaluation results."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory for corrected outputs (defaults to <eval-dir>/corrected)."
    )
    parser.add_argument(
        "--adapter-verification",
        type=str,
        default="../activation_aware_lora_merging_artifacts/experiment/adapter_verification.json",
        help="Optional path to adapter_verification.json."
    )
    args = parser.parse_args()

    eval_dir = Path(args.eval_dir)
    out_dir = Path(args.output_dir) if args.output_dir else (eval_dir / "corrected")
    verif_path = Path(args.adapter_verification) if args.adapter_verification else None

    res = audit_and_reprocess(eval_dir=eval_dir, output_dir=out_dir, adapter_verification_path=verif_path)
    print(res["markdown"])
    print(f"Integrity Audit Passed: {res['integrity']['audit_passed']}")
    return 0 if res["integrity"]["audit_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
