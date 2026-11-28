#!/usr/bin/env python3
"""
Adapter Verification and Audit Script.

Verifies trained LoRA adapter checkpoints across all tasks:
  1. File existence (adapter_config.json, adapter_model.safetensors, training_metadata.json, loss_curve.json)
  2. LoRA Hyperparameter parity (rank=8, alpha=16, target modules: q_proj, v_proj)
  3. Weight numerical health (finite, non-NaN, non-zero, correct matrix dimensions)
  4. Cross-task divergence (adapters are distinct and not copied across tasks)
  5. Smoke forward pass (model loads adapter and computes valid logits/loss)
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional
import torch

# Add project root to sys.path
repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from src.training.checkpoint_manager import load_adapter_checkpoint, load_adapter_weights_into_model
from src.model_loader import load_model_and_tokenizer
from src.training.lora_trainer import StandaloneLoRALinear, inject_lora_into_model
from src.training.training_config import LoRAConfig


def verify_single_adapter(
    adapter_dir: Path,
    task_name: str,
    expected_rank: int = 8,
    expected_alpha: int = 16,
    expected_targets: List[str] = None
) -> Dict[str, Any]:
    if expected_targets is None:
        expected_targets = ["q_proj", "v_proj"]

    res = {
        "task_name": task_name,
        "adapter_dir": str(adapter_dir),
        "exists": adapter_dir.exists(),
        "files_present": {},
        "config_valid": False,
        "weights_valid": False,
        "parameter_count": 0,
        "num_tensors": 0,
        "diagnostics": [],
        "passed": False
    }

    if not adapter_dir.exists():
        res["diagnostics"].append(f"Directory '{adapter_dir}' does not exist.")
        return res

    # 1. Check required files
    req_files = [
        "adapter_config.json",
        "training_metadata.json",
        "loss_curve.json"
    ]
    for rf in req_files:
        p = adapter_dir / rf
        res["files_present"][rf] = p.exists()
        if not p.exists():
            res["diagnostics"].append(f"Missing required file: {rf}")

    weights_file = adapter_dir / "adapter_model.safetensors"
    has_weights = weights_file.exists() or (adapter_dir / "adapter_model.bin").exists()
    res["files_present"]["weights_file"] = has_weights
    if not has_weights:
        res["diagnostics"].append("Missing adapter weights (safetensors or bin).")

    # 2. Check adapter config
    cfg_file = adapter_dir / "adapter_config.json"
    if cfg_file.exists():
        try:
            with open(cfg_file, "r", encoding="utf-8") as f:
                cfg_data = json.load(f)
            r = cfg_data.get("r", cfg_data.get("rank"))
            alpha = cfg_data.get("lora_alpha", cfg_data.get("alpha"))
            targets = cfg_data.get("target_modules", [])
            base_model = cfg_data.get("base_model_name_or_path", "")

            cfg_ok = True
            if "Qwen2.5-0.5B-Instruct" not in base_model:
                res["diagnostics"].append(f"Base model mismatch: expected Qwen2.5-0.5B-Instruct, found '{base_model}'")
                cfg_ok = False
            if r != expected_rank:
                res["diagnostics"].append(f"Rank mismatch: expected {expected_rank}, found {r}")
                cfg_ok = False
            if alpha != expected_alpha:
                res["diagnostics"].append(f"Alpha mismatch: expected {expected_alpha}, found {alpha}")
                cfg_ok = False
            for t in expected_targets:
                if t not in targets:
                    res["diagnostics"].append(f"Missing expected target module: {t}")
                    cfg_ok = False

            res["config_valid"] = cfg_ok
            res["base_model"] = base_model
            res["lora_r"] = r
            res["lora_alpha"] = alpha
            res["target_modules"] = targets
        except Exception as e:
            res["diagnostics"].append(f"Error parsing adapter_config.json: {e}")

    # Check for interrupted training status
    status_file = adapter_dir / "training_status.json"
    if status_file.exists():
        try:
            with open(status_file, "r", encoding="utf-8") as f:
                st_data = json.load(f)
            st_val = st_data.get("status", "UNKNOWN")
            res["training_status"] = st_val
            if st_val == "IN_PROGRESS":
                res["diagnostics"].append("Training was interrupted before completion (status: IN_PROGRESS)!")
                res["status_ok"] = False
            else:
                res["status_ok"] = True
        except Exception as e:
            res["diagnostics"].append(f"Error reading training_status.json: {e}")
            res["status_ok"] = False
    else:
        res["status_ok"] = True  # Not present in legacy mock checkpoints

    # 3. Check weights and compute checksum
    if has_weights:
        try:
            actual_weights_path = weights_file if weights_file.exists() else adapter_dir / "adapter_model.bin"
            import hashlib
            sha = hashlib.sha256()
            with open(actual_weights_path, "rb") as f:
                for chunk in iter(lambda: f.read(65536), b""):
                    sha.update(chunk)
            w_sha256 = sha.hexdigest()
            res["adapter_sha256"] = w_sha256

            ckpt = load_adapter_checkpoint(str(adapter_dir))
            state_dict = ckpt["state_dict"]
            res["num_tensors"] = len(state_dict)

            weights_ok = True
            total_params = 0
            for k, tensor in state_dict.items():
                total_params += tensor.numel()
                if not torch.isfinite(tensor).all():
                    res["diagnostics"].append(f"Non-finite values found in tensor {k}")
                    weights_ok = False
                if (tensor == 0).all():
                    res["diagnostics"].append(f"Tensor {k} is all zeros (untransformed/untrained)!")
                    weights_ok = False

                # Validate LoRA tensor dimensions
                if "lora_A" in k:
                    if tensor.ndim != 2 or tensor.shape[0] != expected_rank:
                        res["diagnostics"].append(f"Invalid lora_A dimension for {k}: {tensor.shape}, expected rank {expected_rank}")
                        weights_ok = False
                elif "lora_B" in k:
                    if tensor.ndim != 2 or tensor.shape[1] != expected_rank:
                        res["diagnostics"].append(f"Invalid lora_B dimension for {k}: {tensor.shape}, expected rank {expected_rank}")
                        weights_ok = False

            res["parameter_count"] = total_params
            res["weights_valid"] = weights_ok
            res["state_dict"] = state_dict
        except Exception as e:
            res["diagnostics"].append(f"Error loading weights: {e}")

    res["passed"] = (
        all(res["files_present"].values()) and
        res["config_valid"] and
        res["weights_valid"] and
        res.get("status_ok", True)
    )
    return res


def run_cross_task_check(task_results: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Verifies that adapters trained on different tasks have divergent, non-identical weights."""
    tasks = list(task_results.keys())
    divergence_report = {"all_distinct": True, "comparisons": []}

    for i in range(len(tasks)):
        for j in range(i + 1, len(tasks)):
            t1, t2 = tasks[i], tasks[j]
            sd1 = task_results[t1].get("state_dict", {})
            sd2 = task_results[t2].get("state_dict", {})

            if not sd1 or not sd2:
                continue

            common_keys = set(sd1.keys()).intersection(set(sd2.keys()))
            if not common_keys:
                continue

            max_diff = 0.0
            identical_tensors = 0
            for k in common_keys:
                w1 = sd1[k].float()
                w2 = sd2[k].float()
                diff = (w1 - w2).abs().max().item()
                if diff > max_diff:
                    max_diff = diff
                if diff < 1e-7:
                    identical_tensors += 1

            is_distinct = max_diff > 1e-5 and identical_tensors < len(common_keys)
            sha1 = task_results[t1].get("adapter_sha256", "")
            sha2 = task_results[t2].get("adapter_sha256", "")
            sha_distinct = (sha1 != sha2) if (sha1 and sha2) else True

            if not is_distinct or not sha_distinct:
                divergence_report["all_distinct"] = False

            divergence_report["comparisons"].append({
                "pair": f"{t1} vs {t2}",
                "common_tensors": len(common_keys),
                "identical_tensors": identical_tensors,
                "max_absolute_difference": max_diff,
                "sha1": sha1[:16] + "..." if sha1 else "N/A",
                "sha2": sha2[:16] + "..." if sha2 else "N/A",
                "checksums_distinct": sha_distinct,
                "is_distinct": is_distinct and sha_distinct
            })

    return divergence_report


def run_forward_smoke_test(
    adapter_results: Dict[str, Dict[str, Any]],
    prefer_mock: bool = False,
    device: str = "cpu",
    torch_dtype: Optional[str] = "float32"
) -> Dict[str, Any]:
    """
    Runs a forward pass with each adapter attached to verify operational health.
    1. Tests the base model first as a baseline to verify finite outputs.
    2. Cleans up GPU memory (del + empty_cache + gc.collect) after each iteration to prevent OOM/fragmentation.
    3. Evaluates each adapter independently in FP32 (or requested precision).
    4. Reports rich diagnostics including NaN/Inf counts, min/max range, and delta vs base.
    """
    smoke_results = {}
    test_prompt = "Question: What is 2 + 2?\nAnswer: 4"

    # Step 1: Baseline base model forward pass test
    base_logits = None
    base_finite = False
    try:
        base_model, tokenizer, meta = load_model_and_tokenizer(
            model_name_or_path="Qwen/Qwen2.5-0.5B-Instruct",
            device=device,
            torch_dtype=torch_dtype,
            prefer_mock=prefer_mock
        )
        tokens = tokenizer(test_prompt, return_tensors="pt")
        if device == "cuda" and torch.cuda.is_available():
            tokens = {k: v.cuda() for k, v in tokens.items()}

        base_model.eval()
        with torch.no_grad():
            base_out = base_model(**tokens)
        b_logits = base_out.logits.detach().float().cpu()
        base_logits = b_logits
        base_finite = torch.isfinite(b_logits).all().item()
        base_nans = torch.isnan(b_logits).sum().item()
        base_infs = torch.isinf(b_logits).sum().item()
        finite_mask = torch.isfinite(b_logits)
        base_min = b_logits[finite_mask].min().item() if finite_mask.any() else 0.0
        base_max = b_logits[finite_mask].max().item() if finite_mask.any() else 0.0

        smoke_results["__base_model__"] = {
            "passed": base_finite,
            "logits_finite": base_finite,
            "nan_count": base_nans,
            "inf_count": base_infs,
            "min_logit": round(base_min, 4),
            "max_logit": round(base_max, 4),
            "device": str(device)
        }
        print(f"  [Base Model Baseline] : {'PASSED' if base_finite else 'FAILED'} (finite: {base_finite}, range: [{base_min:.2f}, {base_max:.2f}])")

        del base_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        import gc
        gc.collect()
    except Exception as e:
        smoke_results["__base_model__"] = {"passed": False, "error": str(e)}
        print(f"  [Base Model Baseline] : FAILED (error: {e})")

    # Step 2: Test each adapter independently with fresh model instance and safe memory cleanup
    for task_name, res in adapter_results.items():
        if not res.get("passed", False):
            smoke_results[task_name] = {"passed": False, "error": "Adapter failed basic verification"}
            continue

        adapter_dir = Path(res["adapter_dir"])
        model = None
        adapter_model = None
        lora_diag = {}
        try:
            # Load fresh base model and tokenizer for this adapter
            model, tokenizer, meta = load_model_and_tokenizer(
                model_name_or_path="Qwen/Qwen2.5-0.5B-Instruct",
                device=device,
                torch_dtype=torch_dtype,
                prefer_mock=prefer_mock
            )
            tokens = tokenizer(test_prompt, return_tensors="pt")
            if device == "cuda" and torch.cuda.is_available():
                tokens = {k: v.cuda() for k, v in tokens.items()}

            is_mock = meta.get("is_mock", False)
            adapter_logits = None

            if not is_mock:
                # Authentic PEFT model reload
                try:
                    from peft import PeftModel
                    adapter_model = PeftModel.from_pretrained(
                        model,
                        str(adapter_dir),
                        torch_dtype=torch.float32 if torch_dtype == "float32" else None
                    )
                    if hasattr(adapter_model, "set_adapter"):
                        adapter_model.set_adapter("default")
                    if hasattr(adapter_model, "enable_adapters"):
                        adapter_model.enable_adapters()

                    abs_sum = float(sum(p.abs().sum().item() for n, p in adapter_model.named_parameters() if "lora_" in n))
                    lora_diag = {
                        "is_peft": True,
                        "injected_modules_count": sum(1 for n, _ in adapter_model.named_modules() if "lora_A" in n),
                        "loaded_tensors_count": sum(1 for n, _ in adapter_model.named_parameters() if "lora_" in n),
                        "abs_weight_sum": abs_sum
                    }
                    adapter_model.eval()
                    with torch.no_grad():
                        outputs = adapter_model(**tokens)
                    adapter_logits = outputs.logits
                except Exception as peft_err:
                    print(f"    [Warning] PeftModel load failed ({peft_err}). Falling back to StandaloneLoRALinear.")
                    adapter_model = None

            if adapter_model is None:
                # StandaloneLoRALinear injection (for mock, offline, or fallback)
                lora_cfg = LoRAConfig(
                    rank=res.get("lora_r", 8),
                    alpha=res.get("lora_alpha", 16),
                    target_modules=res.get("target_modules", ["q_proj", "v_proj"])
                )
                adapter_model, lora_mods = inject_lora_into_model(model, lora_cfg, force_standalone=True)
                ckpt = load_adapter_checkpoint(str(adapter_dir))
                state_dict = ckpt["state_dict"]
                lora_diag = load_adapter_weights_into_model(adapter_model, state_dict, lora_mods)

                adapter_model.eval()
                with torch.no_grad():
                    outputs = adapter_model(**tokens)
                adapter_logits = outputs.logits

            # Numerical diagnostics
            finite = torch.isfinite(adapter_logits).all().item()
            nan_cnt = torch.isnan(adapter_logits).sum().item()
            inf_cnt = torch.isinf(adapter_logits).sum().item()
            finite_mask = torch.isfinite(adapter_logits)
            min_l = adapter_logits[finite_mask].min().item() if finite_mask.any() else 0.0
            max_l = adapter_logits[finite_mask].max().item() if finite_mask.any() else 0.0

            # Divergence vs base model baseline
            delta_vs_base = 0.0
            mean_delta_vs_base = 0.0
            if base_logits is not None:
                diff_tensor = (adapter_logits.detach().float().cpu() - base_logits).abs()
                delta_vs_base = diff_tensor.max().item()
                mean_delta_vs_base = diff_tensor.mean().item()

            passed = finite and (delta_vs_base > 1e-5)
            err_msg = None
            if not finite:
                err_msg = "Non-finite logits detected"
            elif delta_vs_base <= 1e-5:
                err_msg = f"Zero logit divergence from base model (delta_vs_base={delta_vs_base:.6f}) despite non-zero weights!"

            smoke_results[task_name] = {
                "passed": passed,
                "error": err_msg,
                "output_shape": list(adapter_logits.shape),
                "logits_finite": finite,
                "nan_count": nan_cnt,
                "inf_count": inf_cnt,
                "min_logit": round(min_l, 4),
                "max_logit": round(max_l, 4),
                "delta_vs_base": round(delta_vs_base, 6),
                "mean_delta_vs_base": round(mean_delta_vs_base, 6),
                "injected_modules_count": lora_diag.get("injected_modules_count", 0),
                "loaded_tensors_count": lora_diag.get("loaded_tensors_count", 0),
                "abs_weight_sum": round(lora_diag.get("abs_weight_sum", 0.0), 4),
                "is_mock": is_mock,
                "device": str(device)
            }
        except Exception as e:
            smoke_results[task_name] = {"passed": False, "error": str(e)}
        finally:
            # Guaranteed memory cleanup to prevent accumulation and fragmentation
            if adapter_model is not None:
                del adapter_model
            if model is not None:
                del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            import gc
            gc.collect()

    return smoke_results


def run_adapter_verification(
    adapters_base_dir: str = "artifacts/adapters",
    output_report_path: str = "artifacts/experiment/adapter_verification.json",
    tasks: Optional[List[str]] = None,
    smoke_test: bool = True,
    device: str = "cpu",
    torch_dtype: Optional[str] = "float32",
    prefer_mock: bool = False
) -> bool:
    print("=" * 70)
    print(" INDEPENDENT LoRA ADAPTER VERIFICATION & HEALTH AUDIT ")
    print("=" * 70)

    base_dir = Path(adapters_base_dir)
    if tasks is None:
        tasks = ["boolq", "gsm8k", "arc_easy"]

    report_out = Path(output_report_path)
    report_out.parent.mkdir(parents=True, exist_ok=True)

    task_results = {}
    all_passed = True

    for task in tasks:
        task_dir = base_dir / task
        print(f"\n[Auditing Adapter: {task.upper()}] at '{task_dir}'...")
        res = verify_single_adapter(task_dir, task)
        task_results[task] = res

        print(f"  Directory Exists   : {res['exists']}")
        print(f"  Required Files     : {all(res['files_present'].values())}")
        print(f"  Config Valid (r=8) : {res['config_valid']}")
        print(f"  Weights Valid      : {res['weights_valid']}")
        print(f"  Parameter Count    : {res['parameter_count']}")

        if not res["passed"]:
            print(f"  [STATUS: FAILED] Diagnostics: {res['diagnostics']}")
            all_passed = False
        else:
            print("  [STATUS: PASSED]")

    # Check cross-task divergence
    print("\n[Cross-Task Distinctness Check]")
    divergence = run_cross_task_check(task_results)
    for comp in divergence["comparisons"]:
        print(f"  {comp['pair']:<18}: Max Abs Diff = {comp['max_absolute_difference']:.6f} | Distinct: {comp['is_distinct']}")
    if not divergence["all_distinct"]:
        print("  [WARNING] Some adapters appear identical or share weights!")
        all_passed = False
    else:
        print("  Cross-Task Distinctness: PASSED (All adapters are unique).")

    # Smoke test
    smoke_res = {}
    if smoke_test:
        print(f"\n[Forward Pass Smoke Test] (device={device}, dtype={torch_dtype}, prefer_mock={prefer_mock})")
        smoke_res = run_forward_smoke_test(task_results, prefer_mock=prefer_mock, device=device, torch_dtype=torch_dtype)
        for t in tasks:
            s_data = smoke_res.get(t, {})
            s_ok = s_data.get("passed", False)
            finite_val = s_data.get("logits_finite", False)
            delta_val = s_data.get("delta_vs_base", 0.0)
            mean_delta_val = s_data.get("mean_delta_vs_base", 0.0)
            abs_sum = s_data.get("abs_weight_sum", 0.0)
            mods_cnt = s_data.get("injected_modules_count", 0)
            tens_cnt = s_data.get("loaded_tensors_count", 0)
            print(f"  {t:<18}: {'PASSED' if s_ok else 'FAILED'} (finite: {finite_val}, delta_vs_base: {delta_val:.6f}, mean_delta: {mean_delta_val:.6f}, abs_sum: {abs_sum:.2f}, modules: {mods_cnt}, tensors: {tens_cnt})")
            if not s_ok:
                if "error" in s_data:
                    print(f"    --> Error: {s_data['error']}")
                else:
                    print(f"    --> NaNs: {s_data.get('nan_count', 0)}, Infs: {s_data.get('inf_count', 0)}, Range: [{s_data.get('min_logit', 'N/A')}, {s_data.get('max_logit', 'N/A')}]")
                all_passed = False

    # Clean state dicts before writing to JSON
    cleaned_tasks = {}
    for t, data in task_results.items():
        data_copy = {k: v for k, v in data.items() if k != "state_dict"}
        cleaned_tasks[t] = data_copy

    full_report = {
        "audit_passed": all_passed,
        "adapters_directory": str(base_dir),
        "tasks": cleaned_tasks,
        "divergence_audit": divergence,
        "smoke_test_results": smoke_res
    }

    with open(report_out, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)

    print("\n" + "=" * 70)
    print(f"OVERALL ADAPTER AUDIT STATUS: {'PASSED' if all_passed else 'FAILED'}")
    print(f"Full verification report saved to: {report_out}")
    print("=" * 70)
    return all_passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Audit and verify trained LoRA adapters.")
    parser.add_argument("--adapters-dir", type=str, default="artifacts/adapters", help="Base directory of adapters")
    parser.add_argument("--output-report", type=str, default="artifacts/experiment/adapter_verification.json", help="Path for JSON report")
    parser.add_argument("--tasks", nargs="+", default=["boolq", "gsm8k", "arc_easy"], help="List of tasks to verify")
    parser.add_argument("--device", type=str, default="cpu", help="Device for forward pass (cpu or cuda)")
    parser.add_argument("--torch-dtype", type=str, default="float32", choices=["float32", "float16", "bfloat16", "auto"], help="Precision for forward pass verification")
    parser.add_argument("--prefer-mock", action="store_true", help="Use mock model rather than loading real Qwen base weights")
    parser.add_argument("--no-smoke", action="store_true", help="Skip forward pass smoke test")
    args = parser.parse_args()

    ok = run_adapter_verification(
        adapters_base_dir=args.adapters_dir,
        output_report_path=args.output_report,
        tasks=args.tasks,
        smoke_test=not args.no_smoke,
        device=args.device,
        torch_dtype=args.torch_dtype,
        prefer_mock=args.prefer_mock
    )
    if not ok:
        sys.exit(1)
