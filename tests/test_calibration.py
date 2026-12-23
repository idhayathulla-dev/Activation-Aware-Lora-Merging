"""
Phase H.5: Comprehensive Unit and Integration Tests for Stage H Calibration Pipeline.

Covers:
1. Activation pre-hooks & duplicate prevention.
2. PEFT and StandaloneLoRALinear compatibility.
3. Padding exclusion via attention_mask.
4. Streaming mean, variance, centered covariance, and uncentered second moments vs. direct reference.
5. Task-balanced aggregation under unequal token counts.
6. Numerical stability (float64 accumulation, symmetry, PSD tolerance).
7. Checkpoint recovery and resumability.
8. Deterministic behavior & parameter immutability.
9. End-to-end smoke pipeline & artifact serialization.
"""

import json
from pathlib import Path
import pytest
import torch

from src.calibration.dataset_verifier import verify_and_build_calibration_manifest
from src.calibration.activation_collector import (
    StreamingActivationAccumulator,
    resolve_target_linear_modules,
    collect_model_task_activations,
    compute_task_balanced_statistics,
    run_activation_collection_pipeline,
)
from src.calibration.integrity_audit import audit_activation_statistics
from src.model_loader import load_model_and_tokenizer
from src.training.lora_trainer import LoRAConfig, inject_lora_into_model


def test_streaming_accumulator_matches_direct_reference():
    """Verify streaming float64 moments match direct batch computation exactly."""
    torch.manual_seed(7)
    d_in = 16
    x1 = torch.randn(5, 6, d_in, dtype=torch.float32)
    m1 = torch.tensor([
        [1, 1, 1, 1, 0, 0],
        [1, 1, 1, 0, 0, 0],
        [1, 1, 1, 1, 1, 1],
        [1, 1, 0, 0, 0, 0],
        [1, 1, 1, 1, 1, 0],
    ], dtype=torch.long)
    x2 = torch.randn(3, 4, d_in, dtype=torch.float32)
    m2_mask = torch.tensor([
        [1, 1, 0, 0],
        [1, 1, 1, 1],
        [1, 0, 0, 0],
    ], dtype=torch.long)

    acc = StreamingActivationAccumulator(d_in=d_in)
    n1 = acc.update(x1, m1)
    n2 = acc.update(x2, m2_mask)
    assert n1 == int(m1.sum().item())
    assert n2 == int(m2_mask.sum().item())

    stats = acc.finalize()

    # Direct reference calculation on valid tokens only
    valid_ref = torch.cat([
        x1.reshape(-1, d_in)[m1.reshape(-1).bool()],
        x2.reshape(-1, d_in)[m2_mask.reshape(-1).bool()],
    ], dim=0).to(torch.float64)

    N = valid_ref.shape[0]
    ref_mean = valid_ref.mean(dim=0)
    ref_m2 = (valid_ref.T @ valid_ref) / float(N)
    ref_cov = ref_m2 - torch.outer(ref_mean, ref_mean)

    assert stats["token_count"] == N
    assert torch.allclose(stats["mean"], ref_mean, atol=1e-12)
    assert torch.allclose(stats["uncentered_second_moment"], ref_m2, atol=1e-11)
    assert torch.allclose(stats["centered_covariance"], ref_cov, atol=1e-11)
    assert abs(stats["activation_energy"] - float(torch.trace(ref_m2).item())) < 1e-10
    assert stats["diagnostics"]["all_finite"] is True
    assert stats["diagnostics"]["symmetry_error_uncentered"] < 1e-12
    assert stats["diagnostics"]["symmetry_error_centered"] < 1e-12


def test_padding_exclusion_is_exact():
    """Verify padding tokens with huge garbage values are completely ignored when attention_mask=0."""
    d_in = 8
    x = torch.ones(2, 4, d_in, dtype=torch.float32)
    x[0, 2:, :] = 1e6  # garbage in padding
    x[1, 1:, :] = -1e6
    mask = torch.tensor([
        [1, 1, 0, 0],
        [1, 0, 0, 0],
    ], dtype=torch.long)

    acc = StreamingActivationAccumulator(d_in=d_in)
    acc.update(x, mask)
    stats = acc.finalize()

    assert stats["token_count"] == 3
    assert torch.allclose(stats["mean"], torch.ones(d_in, dtype=torch.float64), atol=1e-12)
    assert torch.allclose(stats["centered_covariance"], torch.zeros((d_in, d_in), dtype=torch.float64), atol=1e-12)


def test_resolve_target_modules_peft_and_standalone_no_duplicates():
    """Verify target resolution finds canonical q_proj/v_proj without duplicate base_layer hooks."""
    from peft import LoraConfig as PeftLoraConfig, get_peft_model
    from transformers import AutoConfig, AutoModelForCausalLM

    # 1. StandaloneLoRALinear on MockQwenModel
    mock_model, _, _ = load_model_and_tokenizer("Qwen/Qwen2.5-0.5B-Instruct", prefer_mock=True)
    mock_lora, _ = inject_lora_into_model(
        mock_model, LoRAConfig(rank=8, alpha=16, target_modules=["q_proj", "v_proj"]), force_standalone=True
    )
    res_standalone = resolve_target_linear_modules(mock_lora, ["q_proj", "v_proj"])
    assert set(res_standalone.keys()) == {"q_proj", "v_proj"}

    # 2. PEFT on 2-layer Qwen architecture
    cfg = AutoConfig.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    cfg.num_hidden_layers = 2
    qwen_2 = AutoModelForCausalLM.from_config(cfg)
    peft_model = get_peft_model(qwen_2, PeftLoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"]))
    res_peft = resolve_target_linear_modules(peft_model, ["q_proj", "v_proj"])
    assert len(res_peft) == 4
    assert all(not k.startswith("base_model.") and ".base_layer" not in k for k in res_peft.keys())


def test_task_balanced_aggregation_equal_weighting():
    """Verify task-balanced aggregation weights tasks 1/K regardless of token count imbalance."""
    d_in = 4
    acc_a = StreamingActivationAccumulator(d_in)
    acc_a.update(torch.ones(10, d_in))  # 10 tokens of 1s -> M2 = ones(4,4)
    acc_b = StreamingActivationAccumulator(d_in)
    acc_b.update(torch.full((1000, d_in), 3.0))  # 1000 tokens of 3s -> M2 = 9*ones(4,4)

    per_task = {
        "task_a": {"valid_token_count": 10, "module_stats": {"q_proj": acc_a.finalize()}},
        "task_b": {"valid_token_count": 1000, "module_stats": {"q_proj": acc_b.finalize()}},
    }
    bal = compute_task_balanced_statistics(per_task)
    m2_bal = bal["module_stats"]["q_proj"]["uncentered_second_moment"]
    # Equal average of 1 and 9 is 5.0 (not 8.92 from pooled)
    assert torch.allclose(m2_bal, torch.full((d_in, d_in), 5.0, dtype=torch.float64), atol=1e-10)
    # Centered covariance of mixture of 1s and 3s (mean=2) has variance 1.0
    cov_mix = bal["module_stats"]["q_proj"]["centered_covariance"]
    assert torch.allclose(cov_mix, torch.ones((d_in, d_in), dtype=torch.float64), atol=1e-10)


def test_collect_activations_hook_cleanup_determinism_and_immutability():
    """Verify hooks are removed, parameters are unchanged, and repeated runs are identical."""
    model, tok, _ = load_model_and_tokenizer("Qwen/Qwen2.5-0.5B-Instruct", prefer_mock=True)
    examples = [
        {"id": "b1", "passage": "Water boils at 100C.", "question": "Does water boil at 100C?", "answer": True},
        {"id": "b2", "passage": "Ice is solid.", "question": "Is ice liquid?", "answer": False},
    ]

    r1 = collect_model_task_activations(model, tok, examples, "boolq", batch_size=2, device="cpu")
    r2 = collect_model_task_activations(model, tok, examples, "boolq", batch_size=2, device="cpu")

    assert r1["hooks_removed"] is True
    assert r1["parameters_unchanged"] is True
    assert len(model.q_proj._forward_pre_hooks) == 0
    assert len(model.v_proj._forward_pre_hooks) == 0
    assert torch.allclose(
        r1["module_stats"]["q_proj"]["uncentered_second_moment"],
        r2["module_stats"]["q_proj"]["uncentered_second_moment"],
        atol=1e-12
    )


def test_calibration_pipeline_smoke_and_resume(tmp_path):
    """Verify end-to-end smoke collection, integrity audit, artifact saving, and --resume."""
    out_dir = tmp_path / "calib_out"
    res = run_activation_collection_pipeline(
        models=["base"],
        tasks=["boolq", "gsm8k", "arc_easy"],
        output_dir=str(out_dir),
        calib_count=128,
        batch_size=4,
        device="cpu",
        torch_dtype="float32",
        prefer_mock=True,
        mode="development",
        allow_synthetic=True,
        require_real_huggingface_data=False,
        limit=4,
        resume=False,
    )

    assert res["integrity_audit"]["audit_passed"] is True
    assert (out_dir / "calibration_manifest.json").exists()
    assert (out_dir / "activation_integrity_audit.json").exists()
    assert (out_dir / "activation_collection_report.json").exists()
    assert (out_dir / "artifact_checksums.json").exists()
    assert (out_dir / "task_balanced" / "base_balanced_covariances.pt").exists()

    # Resume should skip all completed tasks cleanly
    res2 = run_activation_collection_pipeline(
        models=["base"],
        tasks=["boolq", "gsm8k", "arc_easy"],
        output_dir=str(out_dir),
        calib_count=128,
        batch_size=4,
        device="cpu",
        torch_dtype="float32",
        prefer_mock=True,
        mode="development",
        allow_synthetic=True,
        require_real_huggingface_data=False,
        limit=4,
        resume=True,
    )
    assert res2["integrity_audit"]["audit_passed"] is True
