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
    generate_greedy,
    validate_prediction_file,
    validate_checkpoint_file,
    atomic_write_json,
    build_evaluation_config,
    DEFAULT_CHECKPOINT_INTERVAL
)
from src.model_loader import load_model_and_tokenizer
from src.training.checkpoint_manager import save_adapter_checkpoint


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


# ==============================================================================
# 5. Resumable Evaluation, Atomic Writes, Progress & Validation Tests
# ==============================================================================

def _create_mock_adapter(adapter_dir: Path, task_name: str):
    """Creates a minimal valid mock adapter directory for testing."""
    torch.manual_seed(42)
    sd = {
        "base_model.model.q_proj.lora_A.weight": torch.randn(8, 896) * 0.05,
        "base_model.model.q_proj.lora_B.weight": torch.randn(896, 8) * 0.05,
        "base_model.model.v_proj.lora_A.weight": torch.randn(8, 896) * 0.05,
        "base_model.model.v_proj.lora_B.weight": torch.randn(128, 8) * 0.05,
    }
    cfg = {"rank": 8, "alpha": 16, "target_modules": ["q_proj", "v_proj"]}
    save_adapter_checkpoint(
        output_dir=str(adapter_dir / task_name),
        adapter_state_dict=sd,
        lora_config=cfg,
        base_model_name="Qwen/Qwen2.5-0.5B-Instruct",
        training_metadata={"task_name": task_name},
        training_log={},
        validation_metrics={}
    )


def test_atomic_write_json_replaces_atomically_without_leftovers(tmp_path):
    """Verify atomic_write_json writes valid JSON and leaves no temporary files."""
    target = tmp_path / "nested" / "test_file.json"
    atomic_write_json(target, {"key": "initial", "count": 1})
    assert target.exists()
    assert json.loads(target.read_text(encoding="utf-8")) == {"key": "initial", "count": 1}

    atomic_write_json(target, {"key": "updated", "count": 2})
    assert json.loads(target.read_text(encoding="utf-8")) == {"key": "updated", "count": 2}
    leftovers = [p for p in target.parent.iterdir() if p.name.endswith(".tmp")]
    assert leftovers == []


def test_validate_prediction_file_rejects_corrupted_json(tmp_path):
    """Verify corrupted JSON prediction file is rejected."""
    pred_file = tmp_path / "base_boolq_predictions.json"
    pred_file.write_text("{corrupted json: [", encoding="utf-8")
    cfg = build_evaluation_config("Qwen/Qwen2.5-0.5B-Instruct", "main", "float32", "development", True, 2)

    ok, data, reason = validate_prediction_file(
        pred_file, "base", "boolq", 2, "fp_123", cfg
    )
    assert ok is False
    assert data is None
    assert "Corrupted" in reason


def test_validate_prediction_file_rejects_incorrect_count(tmp_path):
    """Verify prediction file with wrong prediction count is rejected."""
    pred_file = tmp_path / "base_boolq_predictions.json"
    cfg = build_evaluation_config("Qwen/Qwen2.5-0.5B-Instruct", "main", "float32", "development", True, 5)
    atomic_write_json(pred_file, {
        "model_variant": "base",
        "task_name": "boolq",
        "dataset_fingerprint": "fp_123",
        "evaluation_config": cfg,
        "model_metadata": {"model_variant": "base", "is_mock": True},
        "metrics": {"accuracy": 0.5, "total": 2, "correct": 1, "extraction_rate": 1.0},
        "predictions": [
            {"example_id": "1", "is_correct": True},
            {"example_id": "2", "is_correct": False},
        ]
    })

    ok, _, reason = validate_prediction_file(
        pred_file, "base", "boolq", 5, "fp_123", cfg
    )
    assert ok is False
    assert "count mismatch" in reason.lower()


def test_validate_prediction_file_rejects_mismatched_fingerprint(tmp_path):
    """Verify prediction file with mismatched dataset fingerprint is rejected."""
    pred_file = tmp_path / "base_boolq_predictions.json"
    cfg = build_evaluation_config("Qwen/Qwen2.5-0.5B-Instruct", "main", "float32", "development", True, 2)
    atomic_write_json(pred_file, {
        "model_variant": "base",
        "task_name": "boolq",
        "dataset_fingerprint": "old_fingerprint_abc",
        "evaluation_config": cfg,
        "model_metadata": {"model_variant": "base", "is_mock": True},
        "metrics": {"accuracy": 0.5, "total": 2, "correct": 1, "extraction_rate": 1.0},
        "predictions": [
            {"example_id": "1", "is_correct": True},
            {"example_id": "2", "is_correct": False},
        ]
    })

    ok, _, reason = validate_prediction_file(
        pred_file, "base", "boolq", 2, "new_fingerprint_xyz", cfg
    )
    assert ok is False
    assert "fingerprint mismatch" in reason.lower()


def test_resume_skips_completed_base_and_resumes_interrupted_adapter(tmp_path, monkeypatch):
    """
    Verify:
    1. Completed BASE tasks are skipped without re-running or modifying BASE prediction files.
    2. Progress is saved immediately after each completed task.
    3. Resuming after an interrupted adapter evaluation finishes remaining tasks and writes final report.
    4. Final report is NOT written if an evaluation is interrupted mid-run.
    """
    adapters_dir = tmp_path / "adapters"
    _create_mock_adapter(adapters_dir, "boolq")
    out_dir = tmp_path / "eval_out"

    # Simulate an interrupted run during boolq adapter on arc_easy
    from src.evaluation import evaluator as eval_mod
    original_eval_task = eval_mod.ModelEvaluator.evaluate_task
    call_log = []

    def interrupting_eval_task(self, task_name, examples, max_samples=None, batch_size=1, **kwargs):
        call_log.append((task_name,))
        # Interrupt on the 4th call (base: boolq, arc_easy -> 2 calls; boolq adapter: boolq -> 3rd; arc_easy -> 4th)
        if len(call_log) == 4:
            raise KeyboardInterrupt("Simulated Colab timeout")
        return original_eval_task(self, task_name, examples, max_samples=max_samples, batch_size=batch_size, **kwargs)

    monkeypatch.setattr(eval_mod.ModelEvaluator, "evaluate_task", interrupting_eval_task)

    with pytest.raises(KeyboardInterrupt):
        run_cross_task_evaluation(
            models=["base", "boolq"],
            tasks=["boolq", "arc_easy"],
            adapters_dir=str(adapters_dir),
            output_dir=str(out_dir),
            device="cpu",
            torch_dtype="float32",
            prefer_mock=True,
            mode="development",
            allow_synthetic=True,
            require_real_huggingface_data=False,
            limit=2,
            resume=False
        )

    # Final report MUST NOT exist after interruption
    assert not (out_dir / "cross_task_matrix.json").exists()
    assert not (out_dir / "cross_task_matrix.md").exists()

    # progress.json MUST exist with the 3 completed tasks
    progress_file = out_dir / "progress.json"
    assert progress_file.exists()
    prog = json.loads(progress_file.read_text(encoding="utf-8"))
    assert set(prog["tasks"].keys()) == {"base__boolq", "base__arc_easy", "boolq__boolq"}

    # Record exact content of BASE prediction files to verify they are NOT modified on resume
    base_boolq_file = out_dir / "predictions" / "base_boolq_predictions.json"
    base_arc_file = out_dir / "predictions" / "base_arc_easy_predictions.json"
    orig_base_boolq_bytes = base_boolq_file.read_bytes()
    orig_base_arc_bytes = base_arc_file.read_bytes()

    # Restore normal evaluate_task and track which tasks actually execute on --resume
    resumed_calls = []

    def tracking_eval_task(self, task_name, examples, max_samples=None, batch_size=1, **kwargs):
        resumed_calls.append(task_name)
        return original_eval_task(self, task_name, examples, max_samples=max_samples, batch_size=batch_size, **kwargs)

    monkeypatch.setattr(eval_mod.ModelEvaluator, "evaluate_task", tracking_eval_task)

    report = run_cross_task_evaluation(
        models=["base", "boolq"],
        tasks=["boolq", "arc_easy"],
        adapters_dir=str(adapters_dir),
        output_dir=str(out_dir),
        device="cpu",
        torch_dtype="float32",
        prefer_mock=True,
        mode="development",
        allow_synthetic=True,
        require_real_huggingface_data=False,
        limit=2,
        resume=True
    )

    # Only the 1 missing task (boolq adapter on arc_easy) should have been executed!
    assert resumed_calls == ["arc_easy"]

    # BASE prediction files must remain byte-for-byte unchanged
    assert base_boolq_file.read_bytes() == orig_base_boolq_bytes
    assert base_arc_file.read_bytes() == orig_base_arc_bytes

    # Final reports must now exist with all 4 combinations
    assert (out_dir / "cross_task_matrix.json").exists()
    assert (out_dir / "cross_task_matrix.md").exists()
    assert (out_dir / "reproducibility_manifest.json").exists()
    assert "boolq" in report["evaluation_matrix"]["base"]
    assert "arc_easy" in report["evaluation_matrix"]["base"]
    assert "boolq" in report["evaluation_matrix"]["boolq"]
    assert "arc_easy" in report["evaluation_matrix"]["boolq"]


def test_without_resume_reruns_all_combinations(tmp_path, monkeypatch):
    """Verify that without --resume, existing behavior re-runs all combinations."""
    out_dir = tmp_path / "eval_no_resume"

    run_cross_task_evaluation(
        models=["base"],
        tasks=["boolq"],
        adapters_dir=str(tmp_path / "adapters"),
        output_dir=str(out_dir),
        device="cpu",
        torch_dtype="float32",
        prefer_mock=True,
        mode="development",
        allow_synthetic=True,
        require_real_huggingface_data=False,
        limit=2,
        resume=False
    )

    from src.evaluation import evaluator as eval_mod
    original_eval_task = eval_mod.ModelEvaluator.evaluate_task
    calls = []

    def tracking_eval_task(self, task_name, examples, max_samples=None, batch_size=1, **kwargs):
        calls.append(task_name)
        return original_eval_task(self, task_name, examples, max_samples=max_samples, batch_size=batch_size, **kwargs)

    monkeypatch.setattr(eval_mod.ModelEvaluator, "evaluate_task", tracking_eval_task)

    run_cross_task_evaluation(
        models=["base"],
        tasks=["boolq"],
        adapters_dir=str(tmp_path / "adapters"),
        output_dir=str(out_dir),
        device="cpu",
        torch_dtype="float32",
        prefer_mock=True,
        mode="development",
        allow_synthetic=True,
        require_real_huggingface_data=False,
        limit=2,
        resume=False
    )

    assert calls == ["boolq"]


# ==============================================================================
# 6. Example-Level Checkpointing Tests
# ==============================================================================

def test_example_level_checkpoint_saves_every_50_examples(tmp_path, monkeypatch):
    """Verify checkpoints are saved atomically every 50 examples and cleaned up on completion."""
    assert DEFAULT_CHECKPOINT_INTERVAL == 50
    from src.evaluation import evaluator as eval_mod

    # Fast deterministic mock generate_greedy
    def fast_generate_greedy(model, input_ids, attention_mask=None, max_new_tokens=32, pad_token_id=None, eos_token_id=None):
        extra = torch.full((input_ids.shape[0], 1), 42, dtype=input_ids.dtype, device=input_ids.device)
        return torch.cat([input_ids, extra], dim=-1)

    monkeypatch.setattr(eval_mod, "generate_greedy", fast_generate_greedy)

    out_dir = tmp_path / "ckpt_50_out"
    saved_counts = []
    orig_atomic_write = eval_mod.atomic_write_json

    def spy_atomic_write(target_path, data, indent=2):
        if str(target_path).endswith("_checkpoint.json"):
            saved_counts.append(data["completed_count"])
        return orig_atomic_write(target_path, data, indent=indent)

    monkeypatch.setattr(eval_mod, "atomic_write_json", spy_atomic_write)

    report = run_cross_task_evaluation(
        models=["base"],
        tasks=["boolq"],
        adapters_dir=str(tmp_path / "adapters"),
        output_dir=str(out_dir),
        device="cpu",
        torch_dtype="float32",
        prefer_mock=True,
        mode="development",
        allow_synthetic=True,
        require_real_huggingface_data=False,
        limit=120,
        resume=False
    )

    assert saved_counts == [50, 100]
    assert report["detailed_metrics"]["base"]["boolq"]["total"] == 120

    # Temporary checkpoint should be cleaned up once task completes
    ckpt_file = out_dir / "checkpoints" / "base_boolq_checkpoint.json"
    assert not ckpt_file.exists()

    # progress.json should show completed with 120/120
    prog = json.loads((out_dir / "progress.json").read_text(encoding="utf-8"))
    entry = prog["tasks"]["base__boolq"]
    assert entry["status"] == "completed"
    assert entry["completed_examples"] == 120
    assert entry["total_examples"] == 120
    assert entry["last_completed_index"] == 119


def test_example_level_checkpoint_interruption_and_resume_correctness(tmp_path, monkeypatch):
    """
    Verify interruption at example 65 saves checkpoint at 50, and resuming evaluates only
    remaining examples (50..119) while producing identical final predictions.
    """
    from src.evaluation import evaluator as eval_mod

    generated_indices = []

    def counting_generate_greedy(model, input_ids, attention_mask=None, max_new_tokens=32, pad_token_id=None, eos_token_id=None):
        generated_indices.append(int(input_ids.sum().item()))
        if len(generated_indices) == 65:
            raise KeyboardInterrupt("Simulated interrupt at example 65")
        extra = torch.full((input_ids.shape[0], 1), 42, dtype=input_ids.dtype, device=input_ids.device)
        return torch.cat([input_ids, extra], dim=-1)

    monkeypatch.setattr(eval_mod, "generate_greedy", counting_generate_greedy)

    out_dir = tmp_path / "ckpt_resume_out"
    with pytest.raises(KeyboardInterrupt):
        run_cross_task_evaluation(
            models=["base"],
            tasks=["boolq"],
            adapters_dir=str(tmp_path / "adapters"),
            output_dir=str(out_dir),
            device="cpu",
            torch_dtype="float32",
            prefer_mock=True,
            mode="development",
            allow_synthetic=True,
            require_real_huggingface_data=False,
            limit=120,
            resume=False
        )

    # Verify checkpoint at 50 exists and progress.json reflects 50/120 in_progress
    ckpt_file = out_dir / "checkpoints" / "base_boolq_checkpoint.json"
    assert ckpt_file.exists()
    ckpt_data = json.loads(ckpt_file.read_text(encoding="utf-8"))
    assert ckpt_data["completed_count"] == 50
    assert ckpt_data["last_completed_index"] == 49
    assert len(ckpt_data["predictions"]) == 50

    prog = json.loads((out_dir / "progress.json").read_text(encoding="utf-8"))
    assert prog["tasks"]["base__boolq"]["status"] == "in_progress"
    assert prog["tasks"]["base__boolq"]["completed_examples"] == 50
    assert prog["tasks"]["base__boolq"]["last_completed_index"] == 49

    # Resume and count how many examples are generated
    resumed_gen_count = 0

    def resumed_generate_greedy(model, input_ids, attention_mask=None, max_new_tokens=32, pad_token_id=None, eos_token_id=None):
        nonlocal resumed_gen_count
        resumed_gen_count += 1
        extra = torch.full((input_ids.shape[0], 1), 42, dtype=input_ids.dtype, device=input_ids.device)
        return torch.cat([input_ids, extra], dim=-1)

    monkeypatch.setattr(eval_mod, "generate_greedy", resumed_generate_greedy)

    report = run_cross_task_evaluation(
        models=["base"],
        tasks=["boolq"],
        adapters_dir=str(tmp_path / "adapters"),
        output_dir=str(out_dir),
        device="cpu",
        torch_dtype="float32",
        prefer_mock=True,
        mode="development",
        allow_synthetic=True,
        require_real_huggingface_data=False,
        limit=120,
        resume=True
    )

    # Should only evaluate the remaining 70 examples (120 - 50)
    assert resumed_gen_count == 70
    assert report["detailed_metrics"]["base"]["boolq"]["total"] == 120
    pred_data = json.loads((out_dir / "predictions" / "base_boolq_predictions.json").read_text(encoding="utf-8"))
    assert len(pred_data["predictions"]) == 120
    assert not ckpt_file.exists()


def test_validate_checkpoint_file_rejects_invalid_checkpoints(tmp_path):
    """Verify validate_checkpoint_file rejects corrupted, mismatched, or inconsistent checkpoints."""
    ckpt_file = tmp_path / "base_boolq_checkpoint.json"
    cfg = build_evaluation_config("Qwen/Qwen2.5-0.5B-Instruct", "main", "float32", "development", True, 10)
    eval_subset = [{"id": f"boolq_synth_{i:04d}"} for i in range(10)]
    valid_preds = [{"example_id": f"boolq_synth_{i:04d}", "is_correct": True} for i in range(5)]

    # 1. Corrupted JSON
    ckpt_file.write_text("{bad json", encoding="utf-8")
    ok, _, reason = validate_checkpoint_file(ckpt_file, "base", "boolq", 10, "fp_1", cfg, eval_subset)
    assert ok is False and "Corrupted" in reason

    # 2. Mismatched fingerprint
    base_payload = {
        "model_variant": "base",
        "task_name": "boolq",
        "dataset_fingerprint": "fp_wrong",
        "evaluation_config": cfg,
        "model_metadata": {"model_variant": "base", "is_mock": True},
        "total_examples": 10,
        "completed_count": 5,
        "last_completed_index": 4,
        "predictions": valid_preds
    }
    atomic_write_json(ckpt_file, base_payload)
    ok, _, reason = validate_checkpoint_file(ckpt_file, "base", "boolq", 10, "fp_1", cfg, eval_subset)
    assert ok is False and "fingerprint mismatch" in reason.lower()

    # 3. Mismatched config (torch_dtype)
    bad_cfg_payload = dict(base_payload, dataset_fingerprint="fp_1", evaluation_config=dict(cfg, torch_dtype="bfloat16"))
    atomic_write_json(ckpt_file, bad_cfg_payload)
    ok, _, reason = validate_checkpoint_file(ckpt_file, "base", "boolq", 10, "fp_1", cfg, eval_subset)
    assert ok is False and "config mismatch" in reason.lower()

    # 4. Inconsistent completed_count vs len(predictions)
    bad_cnt_payload = dict(base_payload, dataset_fingerprint="fp_1", completed_count=6)
    atomic_write_json(ckpt_file, bad_cnt_payload)
    ok, _, reason = validate_checkpoint_file(ckpt_file, "base", "boolq", 10, "fp_1", cfg, eval_subset)
    assert ok is False and "count mismatch" in reason.lower()

    # 5. Valid checkpoint passes
    valid_payload = dict(base_payload, dataset_fingerprint="fp_1")
    atomic_write_json(ckpt_file, valid_payload)
    ok, data, reason = validate_checkpoint_file(ckpt_file, "base", "boolq", 10, "fp_1", cfg, eval_subset)
    assert ok is True and data is not None and reason == "Valid"


# ==============================================================================
# 7. Stage G Conservative Extraction & Edge-Case Tests
# ==============================================================================

def test_arc_extraction_handles_human_turn_concatenation_conservatively():
    """Verify AHuman:/BHuman: turn concatenations are extracted without guessing other words."""
    # Valid concatenated turn boundaries
    assert extract_arc_prediction("AHuman: The following is a question.") == "A"
    assert extract_arc_prediction("BHuman: Some context.") == "B"
    assert extract_arc_prediction("CHuman beings have been using...") == "C"
    assert extract_arc_prediction("DHuman resources management...") == "D"
    assert extract_arc_prediction("  BHuman: leading whitespace") == "B"

    # Must NOT match normal English words or invalid choices
    assert extract_arc_prediction("AHumanities students are more likely...") is None
    assert extract_arc_prediction("EHuman: invalid choice letter") is None
    assert extract_arc_prediction("Human: no leading choice") is None
    assert extract_arc_prediction("E") is None
    assert extract_arc_prediction("We refer to Wikipedia articles...") is None
    assert extract_arc_prediction("12345") is None
    assert extract_arc_prediction("   ") is None
    assert extract_arc_prediction(None) is None


def test_boolq_extraction_handles_human_turn_concatenation_and_invalid():
    """Verify yesHuman:/noHuman: turn concatenations are extracted and invalid/ambiguous remain None."""
    assert extract_boolq_prediction("yesHuman: What did the mayor do?") == "yes"
    assert extract_boolq_prediction("noHuman: What does the study show?") == "no"
    assert extract_boolq_prediction("yesHuman beings have been...") == "yes"

    # Invalid / ambiguous
    assert extract_boolq_prediction("Let's analyze the problem step by step.") is None
    assert extract_boolq_prediction("It depends on the context.") is None
    assert extract_boolq_prediction("   ") is None
    assert extract_boolq_prediction(None) is None
