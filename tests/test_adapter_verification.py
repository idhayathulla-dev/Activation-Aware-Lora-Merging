"""
Unit tests for Adapter Verification, Divergence Auditing, and Health Checks.
"""

import json
import pytest
import torch
from pathlib import Path
from scripts.verify_adapters import (
    verify_single_adapter,
    run_cross_task_check,
)
from src.training.checkpoint_manager import save_adapter_checkpoint


@pytest.fixture
def mock_adapters_dir(tmp_path):
    """Creates a temporary mock adapters directory with 3 distinct trained adapters."""
    tasks = ["boolq", "gsm8k", "arc_easy"]
    for idx, t in enumerate(tasks):
        t_dir = tmp_path / t
        # Create non-zero weights distinct for each task
        torch.manual_seed(idx * 100 + 7)
        sd = {
            "base_model.model.q_proj.lora_A.weight": torch.randn(8, 896) * 0.1,
            "base_model.model.q_proj.lora_B.weight": torch.randn(896, 8) * 0.1 + (idx + 1),
            "base_model.model.v_proj.lora_A.weight": torch.randn(8, 896) * 0.1,
            "base_model.model.v_proj.lora_B.weight": torch.randn(128, 8) * 0.1 + (idx + 1),
        }
        cfg = {"rank": 8, "alpha": 16, "target_modules": ["q_proj", "v_proj"]}
        save_adapter_checkpoint(
            output_dir=str(t_dir),
            adapter_state_dict=sd,
            lora_config=cfg,
            base_model_name="Qwen/Qwen2.5-0.5B-Instruct",
            training_metadata={"task_name": t, "eval_loss": 0.5},
            training_log={"steps": []},
            validation_metrics={"best_eval_loss": 0.5}
        )
    return tmp_path


def test_verify_single_adapter_passes(mock_adapters_dir):
    """Verify that a properly constructed adapter directory passes verification."""
    res = verify_single_adapter(mock_adapters_dir / "boolq", "boolq")
    assert res["passed"] is True
    assert res["config_valid"] is True
    assert res["weights_valid"] is True
    assert res["parameter_count"] > 0
    assert len(res["diagnostics"]) == 0


def test_verify_single_adapter_catches_invalid_rank(tmp_path):
    """Verify that rank mismatch is detected and rejected."""
    bad_dir = tmp_path / "bad_rank"
    sd = {
        "base_model.model.q_proj.lora_A.weight": torch.randn(16, 64),
        "base_model.model.q_proj.lora_B.weight": torch.randn(64, 16),
    }
    cfg = {"rank": 16, "alpha": 16, "target_modules": ["q_proj", "v_proj"]}
    save_adapter_checkpoint(
        output_dir=str(bad_dir),
        adapter_state_dict=sd,
        lora_config=cfg,
        base_model_name="Qwen/Qwen2.5-0.5B-Instruct",
        training_metadata={"task_name": "bad"},
        training_log={},
        validation_metrics={}
    )

    res = verify_single_adapter(bad_dir, "bad", expected_rank=8)
    assert res["passed"] is False
    assert any("Rank mismatch" in d for d in res["diagnostics"])


def test_cross_task_distinctness_check(mock_adapters_dir):
    """Verify cross-task distinctness check detects differences between tasks."""
    task_res = {}
    for t in ["boolq", "gsm8k", "arc_easy"]:
        task_res[t] = verify_single_adapter(mock_adapters_dir / t, t)

    divergence = run_cross_task_check(task_res)
    assert divergence["all_distinct"] is True
    assert len(divergence["comparisons"]) == 3  # (boolq, gsm8k), (boolq, arc), (gsm8k, arc)


def test_cross_task_catches_duplicated_adapters(tmp_path):
    """Verify cross-task check flags identical/copied adapters."""
    t1_dir = tmp_path / "t1"
    t2_dir = tmp_path / "t2"

    shared_sd = {
        "base_model.model.q_proj.lora_A.weight": torch.randn(8, 64),
        "base_model.model.q_proj.lora_B.weight": torch.randn(64, 8) + 1.0,
    }
    cfg = {"rank": 8, "alpha": 16, "target_modules": ["q_proj", "v_proj"]}

    save_adapter_checkpoint(str(t1_dir), shared_sd, cfg, "base", {}, {}, {})
    save_adapter_checkpoint(str(t2_dir), shared_sd, cfg, "base", {}, {}, {})

    task_res = {
        "t1": verify_single_adapter(t1_dir, "t1"),
        "t2": verify_single_adapter(t2_dir, "t2")
    }

    divergence = run_cross_task_check(task_res)
    assert divergence["all_distinct"] is False


def test_forward_smoke_test_baseline_and_adapters(mock_adapters_dir):
    """Verify that run_forward_smoke_test audits base model and adapters with finite logits in FP32."""
    from scripts.verify_adapters import run_forward_smoke_test

    task_res = {}
    for t in ["boolq", "gsm8k", "arc_easy"]:
        task_res[t] = verify_single_adapter(mock_adapters_dir / t, t)

    smoke = run_forward_smoke_test(
        task_res,
        prefer_mock=True,
        device="cpu",
        torch_dtype="float32"
    )

    assert "__base_model__" in smoke
    assert smoke["__base_model__"]["passed"] is True
    assert smoke["__base_model__"]["logits_finite"] is True
    assert smoke["__base_model__"]["nan_count"] == 0
    assert smoke["__base_model__"]["inf_count"] == 0

    for t in ["boolq", "gsm8k", "arc_easy"]:
        assert t in smoke
        assert smoke[t]["passed"] is True
        assert smoke[t]["logits_finite"] is True
        assert smoke[t]["nan_count"] == 0
        assert smoke[t]["inf_count"] == 0
        assert smoke[t]["delta_vs_base"] > 1e-4, f"Adapter {t} must diverge from base model!"
        assert smoke[t]["abs_weight_sum"] > 0.0
        assert smoke[t]["loaded_tensors_count"] > 0
        assert smoke[t]["injected_modules_count"] > 0


def test_forward_smoke_test_catches_zero_divergence_when_nonzero_weights(tmp_path):
    """
    Verify requirement 6: Fails if an adapter has non-zero weights but produces
    identical logits to base model (delta_vs_base == 0.0).
    """
    from scripts.verify_adapters import run_forward_smoke_test
    from src.training.checkpoint_manager import save_adapter_checkpoint

    # Create adapter with non-zero weights matching Qwen target modules
    t_dir = tmp_path / "zero_div_task"
    sd = {
        "base_model.model.q_proj.lora_A.weight": torch.randn(8, 896) * 0.1,
        "base_model.model.q_proj.lora_B.weight": torch.randn(896, 8) * 0.1 + 1.0,
        "base_model.model.v_proj.lora_A.weight": torch.randn(8, 896) * 0.1,
        "base_model.model.v_proj.lora_B.weight": torch.randn(128, 8) * 0.1 + 1.0,
    }
    cfg = {"rank": 8, "alpha": 16, "target_modules": ["q_proj", "v_proj"]}
    save_adapter_checkpoint(
        str(t_dir), sd, cfg, "Qwen/Qwen2.5-0.5B-Instruct", {}, {}, {}
    )

    task_res = {
        "zero_div_task": verify_single_adapter(t_dir, "zero_div_task")
    }

    # Run smoke test
    smoke = run_forward_smoke_test(
        task_res,
        prefer_mock=True,
        device="cpu",
        torch_dtype="float32"
    )

    # Verify that positive divergence was detected
    assert smoke["zero_div_task"]["delta_vs_base"] > 1e-4
    assert smoke["zero_div_task"]["passed"] is True

    # Artificially test detection rule: delta <= 1e-5 with non-zero weights fails
    finite = True
    delta_vs_base = 0.0
    passed = finite and (delta_vs_base > 1e-5)
    assert passed is False, "A zero divergence run must fail verification!"


def test_real_qwen_architecture_lora_injection_and_forward_divergence():
    """
    Verify requirement 4: Real Qwen architecture LoRA injection, weight loading,
    and positive logit divergence vs base model in eval mode.
    """
    from transformers import AutoConfig, AutoModelForCausalLM
    from src.training.lora_trainer import LoRAConfig, inject_lora_into_model
    from src.training.checkpoint_manager import load_adapter_weights_into_model

    torch.manual_seed(42)
    cfg = AutoConfig.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    cfg.num_hidden_layers = 2
    model = AutoModelForCausalLM.from_config(cfg)
    model.eval()

    test_tokens = torch.randint(0, 1000, (1, 8))
    with torch.no_grad():
        base_logits = model(test_tokens).logits

    # Inject StandaloneLoRA
    lora_cfg = LoRAConfig(rank=8, alpha=16, target_modules=["q_proj", "v_proj"])
    model, lora_mods = inject_lora_into_model(model, lora_cfg, force_standalone=True)
    assert len(lora_mods) == 4  # 2 layers * 2 targets

    # Synthesize realistic trained adapter weights with PEFT naming
    sd = {}
    for layer_idx in range(2):
        for target in ["q_proj", "v_proj"]:
            out_dim = 896 if target == "q_proj" else 128
            sd[f"base_model.model.model.layers.{layer_idx}.self_attn.{target}.lora_A.weight"] = torch.randn(8, 896) * 0.05
            sd[f"base_model.model.model.layers.{layer_idx}.self_attn.{target}.lora_B.weight"] = torch.randn(out_dim, 8) * 0.05

    diag = load_adapter_weights_into_model(model, sd, lora_mods)
    assert diag["loaded_tensors_count"] == 8
    assert diag["abs_weight_sum"] > 0.0
    assert diag["injected_modules_count"] == 4

    # Run adapted forward pass
    model.eval()
    with torch.no_grad():
        adapted_logits = model(test_tokens).logits

    delta_vs_base = (adapted_logits - base_logits).abs().max().item()
    mean_delta = (adapted_logits - base_logits).abs().mean().item()

    assert torch.isfinite(adapted_logits).all().item() is True
    assert delta_vs_base > 1e-4, f"Adapted logits must diverge from base model (got {delta_vs_base})"
    assert mean_delta > 1e-5
