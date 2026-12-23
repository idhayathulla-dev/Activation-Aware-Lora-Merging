"""Stage H: Calibration Dataset Verification, Activation Collection, and Statistical Estimation."""

from src.calibration.dataset_verifier import verify_and_build_calibration_manifest
from src.calibration.activation_collector import (
    StreamingActivationAccumulator,
    resolve_target_linear_modules,
    collect_model_task_activations,
    compute_task_balanced_statistics,
    run_activation_collection_pipeline,
)
from src.calibration.integrity_audit import audit_activation_statistics

__all__ = [
    "verify_and_build_calibration_manifest",
    "StreamingActivationAccumulator",
    "resolve_target_linear_modules",
    "collect_model_task_activations",
    "compute_task_balanced_statistics",
    "run_activation_collection_pipeline",
    "audit_activation_statistics",
]
