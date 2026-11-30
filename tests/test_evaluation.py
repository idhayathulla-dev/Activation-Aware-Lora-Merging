"""
Unit and Integration Tests for Cross-Task Benchmark Evaluation Pipeline.

Tests:
1. Answer extraction and normalization across BoolQ, GSM8K, and ARC-Easy.
2. Metric calculation and exact-match equivalence rules.
3. ModelEvaluator execution and per-example prediction logging.
4. Cross-task evaluation orchestration, Markdown matrix generation, and reproducibility manifests.
5. Evaluation determinism and failure handling.
"""

import json
from pathlib import Path
import pytest
import torch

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
    generate_greedy
)
from src.model_loader import load_model_and_tokenizer


# ==============================================================================
# 1. Answer Extraction Unit Tests
# ==============================================================================

def test_boolq_extraction():
    # Direct affirmative
    assert extract_boolq_prediction("yes") == "yes"
    assert extract_boolq_prediction("Yes.") == "yes"
    assert extract_boolq_prediction("YES, photosynthesis occurs in leaves.") == "yes"
    assert extract_boolq_prediction("The answer is yes.") == "yes"
    assert extract_boolq_prediction("Answer: YES") == "yes"

    # Direct negative
    assert extract_boolq_prediction("no") == "no"
    assert extract_boolq_prediction("No.") == "no"
    assert extract_boolq_prediction("NO, water does not boil at 20C.") == "no"
    assert extract_boolq_prediction("The answer is no.") == "no"
    assert extract_boolq_prediction("Answer: NO") == "no"

    # Unclear or invalid
    assert extract_boolq_prediction("Maybe it could be.") is None
    assert extract_boolq_prediction("") is None


def test_gsm8k_extraction():
    # Standard delimiter
    assert extract_gsm8k_prediction("So total = 40 + 2 = 42. #### 42") == "42"
    assert extract_gsm8k_prediction("Janet lost 5 dollars. #### -5") == "-5"
    assert extract_gsm8k_prediction("Height is 14.5 cm. #### 14.5") == "14.5"

    # Thousands with commas and currency
    assert extract_gsm8k_prediction("The total cost is $1,250. #### 1,250") == "1250"
    assert extract_gsm8k_prediction("The final answer is $2,400.00.") == "2400"
    assert extract_gsm8k_prediction("Answer: 350") == "350"
    assert extract_gsm8k_prediction("Total is: 85") == "85"

    # Trailing number fallback
    assert extract_gsm8k_prediction("She has 10 apples and buys 5 more so she has 15.") == "15"

    # Invalid
    assert extract_gsm8k_prediction("There are no numbers here.") is None
    assert extract_gsm8k_prediction("") is None


def test_arc_extraction():
    # Standard choice notation
    assert extract_arc_prediction("(A) Evaporation") == "A"
    assert extract_arc_prediction("The correct answer is (B)") == "B"
    assert extract_arc_prediction("Option C is the most accurate.") == "C"
    assert extract_arc_prediction("Answer: D") == "D"
    assert extract_arc_prediction("Choice B: Condensation") == "B"

    # Leading letter notation
    assert extract_arc_prediction("A. It causes precipitation.") == "A"
    assert extract_arc_prediction("B) Mitochondria") == "B"
    assert extract_arc_prediction("C: Chemical change") == "C"

    # Numeric labels standardized to letters
    assert extract_arc_prediction("1") == "A"
    assert extract_arc_prediction("(2)") == "B"
    assert extract_arc_prediction("Answer: 3") == "C"
    assert extract_arc_prediction("4. Sublimation") == "D"

    # Unclear
    assert extract_arc_prediction("None of the above.") is None
    assert extract_arc_prediction("") is None


def test_numeric_normalization():
    assert normalize_numeric_string("1,000") == "1000"
    assert normalize_numeric_string("$45.00") == "45"
    assert normalize_numeric_string("3.14") == "3.14"
    assert normalize_numeric_string("-10") == "-10"
    assert normalize_numeric_string(" 42.0 ") == "42"


# ==============================================================================
# 2. Metric Calculation Tests
# ==============================================================================

def test_compute_metric():
    # BoolQ
    assert compute_metric("yes", True, "boolq") is True
    assert compute_metric("no", False, "boolq") is True
    assert compute_metric("yes", False, "boolq") is False
    assert compute_metric("no", True, "boolq") is False
    assert compute_metric(None, True, "boolq") is False

    # GSM8K
    assert compute_metric("42", "42", "gsm8k") is True
    assert compute_metric("42", "42.0", "gsm8k") is True
    assert compute_metric("1250", "$1,250", "gsm8k") is True
    assert compute_metric("-5", "-5", "gsm8k") is True
    assert compute_metric("40", "42", "gsm8k") is False
    assert compute_metric(None, "42", "gsm8k") is False

    # ARC-Easy
    assert compute_metric("A", "A", "arc_easy") is True
    assert compute_metric("B", "2", "arc_easy") is True
    assert compute_metric("C", "C", "arc_easy") is True
    assert compute_metric("D", "A", "arc_easy") is False
    assert compute_metric(None, "B", "arc_easy") is False


# ==============================================================================
# 3. ModelEvaluator Unit Tests
# ==============================================================================

def test_model_evaluator_execution():
    model, tokenizer, meta = load_model_and_tokenizer(
        model_name_or_path="Qwen/Qwen2.5-0.5B-Instruct",
        prefer_mock=True,
        device="cpu"
    )
    evaluator = ModelEvaluator(model=model, tokenizer=tokenizer, device="cpu")

    dummy_boolq = [
        {"id": "b1", "passage": "Earth orbits the Sun.", "question": "Does Earth orbit the Sun?", "answer": True},
        {"id": "b2", "passage": "Ice is solid water.", "question": "Is ice vapor?", "answer": False}
    ]

    res = evaluator.evaluate_task("boolq", dummy_boolq)
    assert res["total_examples"] == 2
    assert "accuracy" in res
    assert "predictions" in res
    assert len(res["predictions"]) == 2
    assert res["predictions"][0]["example_id"] == "b1"


# ==============================================================================
# 4. Cross-Task Evaluation Pipeline Integration Test
# ==============================================================================

def test_cross_task_pipeline_development_mode(tmp_path):
    out_dir = tmp_path / "eval_results"

    report = run_cross_task_evaluation(
        models=["base"],
        tasks=["boolq", "arc_easy"],
        base_model_name="Qwen/Qwen2.5-0.5B-Instruct",
        adapters_dir=str(tmp_path / "adapters"),
        output_dir=str(out_dir),
        device="cpu",
        torch_dtype="float32",
        prefer_mock=True,
        mode="development",
        allow_synthetic=True,
        require_real_huggingface_data=False,
        limit=3
    )

    # 1. Check return report
    assert "evaluation_matrix" in report
    assert "base" in report["evaluation_matrix"]
    assert "boolq" in report["evaluation_matrix"]["base"]
    assert "arc_easy" in report["evaluation_matrix"]["base"]

    # 2. Check saved files
    matrix_json = out_dir / "cross_task_matrix.json"
    matrix_md = out_dir / "cross_task_matrix.md"
    manifest_json = out_dir / "reproducibility_manifest.json"
    pred_file = out_dir / "predictions" / "base_boolq_predictions.json"

    assert matrix_json.exists()
    assert matrix_md.exists()
    assert manifest_json.exists()
    assert pred_file.exists()

    # 3. Check Markdown table structure
    md_text = matrix_md.read_text(encoding="utf-8")
    assert "| Model | BOOLQ | GSM8K | ARC-EASY |" in md_text
    assert "| Base |" in md_text

    # 4. Check predictions serialization
    with open(pred_file, "r", encoding="utf-8") as pf:
        pred_data = json.load(pf)
    assert pred_data["model_variant"] == "base"
    assert pred_data["task_name"] == "boolq"
    assert len(pred_data["predictions"]) == 3


def test_evaluation_determinism():
    """Verify that repeated greedy evaluation on the same model and inputs produces identical outputs."""
    model, tokenizer, meta = load_model_and_tokenizer(
        model_name_or_path="Qwen/Qwen2.5-0.5B-Instruct",
        prefer_mock=True,
        device="cpu"
    )
    evaluator = ModelEvaluator(model=model, tokenizer=tokenizer, device="cpu")

    examples = [
        {"id": "det_1", "passage": "Gravity attracts masses.", "question": "Does gravity exist?", "answer": True}
    ]

    res1 = evaluator.evaluate_task("boolq", examples)
    res2 = evaluator.evaluate_task("boolq", examples)

    assert res1["predictions"][0]["raw_generated_text"] == res2["predictions"][0]["raw_generated_text"]
    assert res1["predictions"][0]["is_correct"] == res2["predictions"][0]["is_correct"]
