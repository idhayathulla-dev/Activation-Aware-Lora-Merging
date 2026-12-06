"""Cross-Task Evaluation Package."""

from src.evaluation.answer_extractors import (
    extract_boolq_prediction,
    extract_gsm8k_prediction,
    extract_arc_prediction,
    extract_prediction,
    compute_metric,
    normalize_numeric_string
)
from src.evaluation.evaluator import (
    ModelEvaluator,
    run_cross_task_evaluation,
    load_evaluation_model,
    validate_prediction_file,
    validate_checkpoint_file,
    atomic_write_json,
    atomic_write_text,
    DEFAULT_CHECKPOINT_INTERVAL
)

__all__ = [
    "extract_boolq_prediction",
    "extract_gsm8k_prediction",
    "extract_arc_prediction",
    "extract_prediction",
    "compute_metric",
    "normalize_numeric_string",
    "ModelEvaluator",
    "run_cross_task_evaluation",
    "load_evaluation_model",
    "validate_prediction_file",
    "validate_checkpoint_file",
    "atomic_write_json",
    "atomic_write_text",
    "DEFAULT_CHECKPOINT_INTERVAL"
]
