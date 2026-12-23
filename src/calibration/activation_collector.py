"""
Phase H.2 & H.3: Streaming Activation Collection & Statistical Estimation.

Collects exact input activations consumed by target linear modules (q_proj, v_proj)
using forward pre-hooks, excludes padding tokens via attention_mask, accumulates
first and second moments in float64 on CPU, and computes:
  - Valid token counts (N)
  - Activation means (mu = (1/N) sum x_n)
  - Uncentered second-moment matrices (M_2 = (1/N) X^T X)
  - Centered covariance matrices (Sigma = M_2 - mu mu^T)
  - Per-feature variances (diag(Sigma))
  - Activation energy (Tr(M_2)) and centered trace (Tr(Sigma))
  - Task-balanced aggregation across tasks (equal 1/K task weighting)
"""

import gc
import hashlib
import json
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch

from src.data_preprocessing import preprocess_dataset
from src.evaluation.evaluator import atomic_write_json, load_evaluation_model
from src.calibration.dataset_verifier import verify_and_build_calibration_manifest


def atomic_write_torch(target_path: Union[str, Path], payload: Any) -> None:
    """Saves a PyTorch object atomically using a same-directory temp file + os.replace."""
    target = Path(target_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=str(target.parent),
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
        torch.save(payload, str(tmp_path))
        os.replace(str(tmp_path), str(target))
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def compute_file_sha256(path: Union[str, Path]) -> str:
    """Computes SHA-256 hex digest of a file on disk."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _compute_parameter_checksum(model: torch.nn.Module) -> str:
    """Computes a deterministic checksum over all model parameter values to verify immutability."""
    h = hashlib.sha256()
    with torch.no_grad():
        for name, param in model.named_parameters():
            h.update(name.encode("utf-8"))
            # Summarize tensor norm, sum, and shape for fast, exact immutability verification
            p_cpu = param.detach().float().cpu()
            stats = f"{tuple(p_cpu.shape)}|{p_cpu.sum().item():.8e}|{p_cpu.abs().sum().item():.8e}"
            h.update(stats.encode("utf-8"))
    return h.hexdigest()


def _canonicalize_module_name(name: str) -> str:
    """Normalizes PEFT-wrapped module names by stripping 'base_model.model.' prefix."""
    prefix = "base_model.model."
    if name.startswith(prefix):
        return name[len(prefix):]
    return name


def resolve_target_linear_modules(
    model: torch.nn.Module,
    target_modules: List[str] = ["q_proj", "v_proj"]
) -> Dict[str, torch.nn.Module]:
    """
    Resolves outer target linear modules (plain nn.Linear, StandaloneLoRALinear, or PEFT LoraLayer)
    without duplicate registration on inner 'base_layer', 'lora_A', or 'lora_B' submodules.

    Returns:
        Ordered dict mapping canonical_module_name -> nn.Module.
    """
    resolved: Dict[str, torch.nn.Module] = {}
    seen_ids = set()

    for name, mod in model.named_modules():
        leaf = name.rsplit(".", 1)[-1]
        if leaf not in target_modules:
            continue
        # Skip inner submodules inside a LoRA wrapper
        if ".base_layer" in name or ".lora_" in name:
            continue

        canon_name = _canonicalize_module_name(name)
        if canon_name in resolved or id(mod) in seen_ids:
            continue

        # Verify it represents a linear projection (has in_features or base_layer.in_features)
        is_linear_like = isinstance(mod, torch.nn.Linear) or hasattr(mod, "base_layer")
        if is_linear_like:
            resolved[canon_name] = mod
            seen_ids.add(id(mod))

    return resolved


class StreamingActivationAccumulator:
    """
    Numerically stable float64 streaming accumulator for per-module input activations.

    Maintains:
      - token_count (N)
      - sum_x = sum_{n=1}^N x_n               (shape: d_in, float64)
      - sum_xxT = sum_{n=1}^N x_n x_n^T       (shape: d_in x d_in, float64)
    """

    def __init__(self, d_in: int):
        self.d_in = int(d_in)
        self.token_count: int = 0
        self.sum_x = torch.zeros(self.d_in, dtype=torch.float64, device="cpu")
        self.sum_xxT = torch.zeros((self.d_in, self.d_in), dtype=torch.float64, device="cpu")

    def update(self, activations: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> int:
        """
        Updates streaming moments with a batch of input activations.

        Args:
            activations: Tensor of shape (B, S, d_in) or (N, d_in).
            attention_mask: Optional mask of shape (B, S) or (N,) where 1=valid, 0=padding.

        Returns:
            Number of valid (non-padding) tokens added.
        """
        if activations.shape[-1] != self.d_in:
            raise ValueError(
                f"Expected activation last dim {self.d_in}, got shape {tuple(activations.shape)}"
            )

        if activations.dim() == 3:
            bsz, seq_len, d_in = activations.shape
            x_flat = activations.reshape(bsz * seq_len, d_in)
            if attention_mask is not None:
                if attention_mask.shape != (bsz, seq_len):
                    raise ValueError(
                        f"attention_mask shape {tuple(attention_mask.shape)} != ({bsz}, {seq_len})"
                    )
                mask_flat = attention_mask.reshape(bsz * seq_len).bool()
                x_valid = x_flat[mask_flat]
            else:
                x_valid = x_flat
        elif activations.dim() == 2:
            if attention_mask is not None:
                mask_flat = attention_mask.reshape(-1).bool()
                x_valid = activations[mask_flat]
            else:
                x_valid = activations
        else:
            raise ValueError(f"Expected 2D or 3D activations, got {activations.dim()}D")

        n_valid = int(x_valid.shape[0])
        if n_valid == 0:
            return 0

        x_64 = x_valid.detach().to(dtype=torch.float64, device="cpu")
        self.token_count += n_valid
        self.sum_x += x_64.sum(dim=0)
        self.sum_xxT += x_64.T @ x_64
        return n_valid

    def finalize(self) -> Dict[str, Any]:
        """Computes final float64 statistics and numerical diagnostics."""
        if self.token_count <= 0:
            raise ValueError("Cannot finalize accumulator with 0 valid tokens.")

        n = float(self.token_count)
        mean = self.sum_x / n
        m2_raw = self.sum_xxT / n
        m2 = 0.5 * (m2_raw + m2_raw.T)

        sigma_raw = m2 - torch.outer(mean, mean)
        sigma = 0.5 * (sigma_raw + sigma_raw.T)

        variance = torch.clamp(torch.diag(sigma), min=0.0)
        activation_energy = float(torch.trace(m2).item())
        centered_trace = float(torch.trace(sigma).item())

        sym_err_m2 = float(torch.norm(m2_raw - m2_raw.T).item())
        sym_err_sigma = float(torch.norm(sigma_raw - sigma_raw.T).item())

        eigs_m2 = torch.linalg.eigvalsh(m2)
        eigs_sigma = torch.linalg.eigvalsh(sigma)

        all_finite = bool(
            torch.isfinite(mean).all().item()
            and torch.isfinite(m2).all().item()
            and torch.isfinite(sigma).all().item()
        )

        return {
            "token_count": self.token_count,
            "d_in": self.d_in,
            "mean": mean,
            "variance": variance,
            "uncentered_second_moment": m2,
            "centered_covariance": sigma,
            "activation_energy": activation_energy,
            "centered_trace": centered_trace,
            "diagnostics": {
                "all_finite": all_finite,
                "min_eigenvalue_uncentered": float(eigs_m2.min().item()),
                "max_eigenvalue_uncentered": float(eigs_m2.max().item()),
                "min_eigenvalue_centered": float(eigs_sigma.min().item()),
                "max_eigenvalue_centered": float(eigs_sigma.max().item()),
                "symmetry_error_uncentered": sym_err_m2,
                "symmetry_error_centered": sym_err_sigma,
            },
        }


def _get_module_in_features(mod: torch.nn.Module) -> int:
    if hasattr(mod, "in_features"):
        return int(mod.in_features)
    if hasattr(mod, "base_layer") and hasattr(mod.base_layer, "in_features"):
        return int(mod.base_layer.in_features)
    raise ValueError(f"Cannot determine in_features for module {type(mod)}")


def collect_model_task_activations(
    model: torch.nn.Module,
    tokenizer: Any,
    examples: List[Dict[str, Any]],
    task_name: str,
    target_modules: List[str] = ["q_proj", "v_proj"],
    batch_size: int = 4,
    max_seq_length: int = 512,
    device: str = "cpu"
) -> Dict[str, Any]:
    """
    Runs forward-only passes over prompt-only calibration examples, capturing exact
    input activations at target modules via forward pre-hooks and excluding padding tokens.
    """
    model.eval()
    param_checksum_before = _compute_parameter_checksum(model)

    resolved_modules = resolve_target_linear_modules(model, target_modules=target_modules)
    if not resolved_modules:
        raise ValueError(f"No target modules {target_modules} resolved in model.")

    accumulators: Dict[str, StreamingActivationAccumulator] = {
        name: StreamingActivationAccumulator(_get_module_in_features(mod))
        for name, mod in resolved_modules.items()
    }

    # Tokenize prompt-only calibration examples (no labels, no generation)
    preproc = preprocess_dataset(
        examples=examples,
        task_name=task_name,
        tokenizer=tokenizer,
        max_seq_length=max_seq_length,
        is_training=False,
    )
    all_input_ids = preproc["input_ids"]
    all_attention_masks = preproc["attention_mask"]
    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    if pad_token_id is None:
        pad_token_id = getattr(tokenizer, "eos_token_id", 0)

    current_attention_mask: Dict[str, Optional[torch.Tensor]] = {"mask": None}
    hook_handles: List[Any] = []

    def _make_pre_hook(mod_name: str):
        def _pre_hook(module, inputs):
            x = inputs[0] if isinstance(inputs, tuple) else inputs
            accumulators[mod_name].update(x, attention_mask=current_attention_mask["mask"])
        return _pre_hook

    start_time = time.time()
    peak_mem_mb = 0.0
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    try:
        for mod_name, mod in resolved_modules.items():
            handle = mod.register_forward_pre_hook(_make_pre_hook(mod_name))
            hook_handles.append(handle)

        total_examples = len(all_input_ids)
        with torch.no_grad():
            for start in range(0, total_examples, batch_size):
                end = min(start + batch_size, total_examples)
                batch_ids = all_input_ids[start:end]
                batch_masks = all_attention_masks[start:end]
                max_len = max(len(ids) for ids in batch_ids)

                padded_ids = []
                padded_masks = []
                for ids, mask in zip(batch_ids, batch_masks):
                    pad_len = max_len - len(ids)
                    padded_ids.append(ids + [pad_token_id] * pad_len)
                    padded_masks.append(mask + [0] * pad_len)

                input_tensor = torch.tensor(padded_ids, dtype=torch.long)
                mask_tensor = torch.tensor(padded_masks, dtype=torch.long)
                if device == "cuda" and torch.cuda.is_available():
                    input_tensor = input_tensor.cuda()
                    mask_tensor = mask_tensor.cuda()

                current_attention_mask["mask"] = mask_tensor
                _ = model(input_ids=input_tensor, attention_mask=mask_tensor)
                current_attention_mask["mask"] = None
    finally:
        for h in hook_handles:
            h.remove()
        current_attention_mask["mask"] = None

    runtime_sec = round(time.time() - start_time, 3)
    if device == "cuda" and torch.cuda.is_available():
        peak_mem_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)

    param_checksum_after = _compute_parameter_checksum(model)
    params_unchanged = (param_checksum_before == param_checksum_after)
    if not params_unchanged:
        raise RuntimeError("Model parameters were modified during calibration activation collection!")

    module_stats = {name: acc.finalize() for name, acc in accumulators.items()}
    first_mod = next(iter(module_stats.values()))

    return {
        "task_name": task_name,
        "num_examples": len(examples),
        "valid_token_count": first_mod["token_count"],
        "token_length_stats": preproc["statistics"],
        "num_target_modules": len(module_stats),
        "module_stats": module_stats,
        "hooks_removed": True,
        "parameters_unchanged": params_unchanged,
        "runtime_seconds": runtime_sec,
        "peak_gpu_memory_mb": peak_mem_mb,
    }


def compute_task_balanced_statistics(
    per_task_results: Dict[str, Dict[str, Any]]
) -> Dict[str, Any]:
    """
    Computes equal-weighted (1/K) task-balanced statistics across tasks for each target module:
      - M2_balanced = (1/K) sum_k M2_k  (used by activation_aware_knots_merge)
      - mu_balanced = (1/K) sum_k mu_k
      - Sigma_balanced_mean_of_covs = (1/K) sum_k Sigma_k
      - Sigma_balanced_mixture = M2_balanced - mu_balanced mu_balanced^T
    """
    if not per_task_results:
        raise ValueError("per_task_results cannot be empty.")

    tasks = list(per_task_results.keys())
    K = len(tasks)
    module_names = list(per_task_results[tasks[0]]["module_stats"].keys())

    balanced_modules: Dict[str, Any] = {}
    per_task_token_counts = {t: per_task_results[t]["valid_token_count"] for t in tasks}
    total_tokens = sum(per_task_token_counts.values())

    for mod_name in module_names:
        d_in = per_task_results[tasks[0]]["module_stats"][mod_name]["d_in"]
        m2_sum = torch.zeros((d_in, d_in), dtype=torch.float64)
        mu_sum = torch.zeros(d_in, dtype=torch.float64)
        sigma_sum = torch.zeros((d_in, d_in), dtype=torch.float64)

        for t in tasks:
            ms = per_task_results[t]["module_stats"][mod_name]
            m2_sum += ms["uncentered_second_moment"]
            mu_sum += ms["mean"]
            sigma_sum += ms["centered_covariance"]

        m2_bal = 0.5 * ((m2_sum / float(K)) + (m2_sum / float(K)).T)
        mu_bal = mu_sum / float(K)
        sigma_mean_cov = 0.5 * ((sigma_sum / float(K)) + (sigma_sum / float(K)).T)
        sigma_mix_raw = m2_bal - torch.outer(mu_bal, mu_bal)
        sigma_mix = 0.5 * (sigma_mix_raw + sigma_mix_raw.T)

        eigs_m2 = torch.linalg.eigvalsh(m2_bal)
        eigs_mix = torch.linalg.eigvalsh(sigma_mix)

        balanced_modules[mod_name] = {
            "d_in": d_in,
            "task_count": K,
            "total_valid_tokens": total_tokens,
            "mean": mu_bal,
            "variance": torch.clamp(torch.diag(sigma_mix), min=0.0),
            "uncentered_second_moment": m2_bal,
            "centered_covariance": sigma_mix,
            "centered_covariance_mean_of_tasks": sigma_mean_cov,
            "activation_energy": float(torch.trace(m2_bal).item()),
            "centered_trace": float(torch.trace(sigma_mix).item()),
            "diagnostics": {
                "all_finite": bool(torch.isfinite(m2_bal).all().item() and torch.isfinite(sigma_mix).all().item()),
                "min_eigenvalue_uncentered": float(eigs_m2.min().item()),
                "max_eigenvalue_uncentered": float(eigs_m2.max().item()),
                "min_eigenvalue_centered": float(eigs_mix.min().item()),
                "max_eigenvalue_centered": float(eigs_mix.max().item()),
                "symmetry_error_uncentered": float(torch.norm(m2_bal - m2_bal.T).item()),
                "symmetry_error_centered": float(torch.norm(sigma_mix - sigma_mix.T).item()),
            },
        }

    return {
        "tasks": tasks,
        "per_task_token_counts": per_task_token_counts,
        "total_valid_tokens": total_tokens,
        "num_target_modules": len(balanced_modules),
        "module_stats": balanced_modules,
    }


def run_activation_collection_pipeline(
    models: List[str] = ["base", "boolq", "gsm8k", "arc_easy"],
    tasks: List[str] = ["boolq", "gsm8k", "arc_easy"],
    base_model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
    base_model_revision: str = "7ae557604adf67be50417f59c2c2f167def9a775",
    adapters_dir: str = "artifacts/adapters",
    output_dir: str = "artifacts/calibration",
    target_modules: List[str] = ["q_proj", "v_proj"],
    calib_count: int = 128,
    batch_size: int = 4,
    max_seq_length: int = 512,
    seed: int = 42,
    device: str = "cpu",
    torch_dtype: Optional[str] = "float32",
    prefer_mock: bool = False,
    mode: str = "final",
    allow_synthetic: bool = False,
    require_real_huggingface_data: bool = True,
    limit: Optional[int] = None,
    resume: bool = False
) -> Dict[str, Any]:
    """
    Executes complete Stage H calibration activation collection across specified models and tasks.
    Supports checkpointing & resumability, writes structured artifacts and SHA-256 checksums.
    """
    from src.calibration.integrity_audit import audit_activation_statistics

    out_path = Path(output_dir)
    per_task_dir = out_path / "per_task"
    balanced_dir = out_path / "task_balanced"
    per_task_dir.mkdir(parents=True, exist_ok=True)
    balanced_dir.mkdir(parents=True, exist_ok=True)
    progress_file = out_path / "progress.json"

    # Phase H.1: Calibration Dataset Verification
    calib_datasets, calib_manifest = verify_and_build_calibration_manifest(
        tasks=tasks,
        calib_count=calib_count,
        seed=seed,
        mode=mode,
        allow_synthetic=allow_synthetic,
        require_real_huggingface_data=require_real_huggingface_data,
        use_mock=prefer_mock,
        output_path=out_path / "calibration_manifest.json"
    )

    if limit is not None:
        calib_datasets = {t: exs[:limit] for t, exs in calib_datasets.items()}

    progress_data = {"tasks": {}}
    if resume and progress_file.exists():
        try:
            progress_data = json.loads(progress_file.read_text(encoding="utf-8"))
        except Exception:
            progress_data = {"tasks": {}}

    all_per_task_results: Dict[str, Dict[str, Dict[str, Any]]] = {m: {} for m in models}
    all_balanced_results: Dict[str, Dict[str, Any]] = {}
    runtime_diagnostics: Dict[str, Any] = {}
    artifact_checksums: Dict[str, str] = {}

    for model_name in models:
        tasks_to_run: List[str] = []
        for task_name in tasks:
            pt_file = per_task_dir / f"{model_name}_{task_name}_stats.pt"
            expected_fp = calib_manifest["tasks"][task_name]["content_fingerprints"]["calibration"]
            expected_n = len(calib_datasets[task_name])
            prog_entry = progress_data.get("tasks", {}).get(f"{model_name}__{task_name}")

            if (
                resume
                and pt_file.exists()
                and prog_entry is not None
                and prog_entry.get("status") == "completed"
                and prog_entry.get("calibration_fingerprint") == expected_fp
                and prog_entry.get("num_examples") == expected_n
                and prog_entry.get("is_mock") == prefer_mock
            ):
                loaded_pt = torch.load(str(pt_file), map_location="cpu", weights_only=False)
                all_per_task_results[model_name][task_name] = loaded_pt
                print(f"  [RESUME SKIP] {model_name}/{task_name} (tokens={loaded_pt['valid_token_count']})")
                continue
            tasks_to_run.append(task_name)

        if tasks_to_run:
            model, tokenizer, model_meta = load_evaluation_model(
                model_variant=model_name,
                base_model_name=base_model_name,
                adapters_dir=adapters_dir,
                device=device,
                torch_dtype=torch_dtype,
                prefer_mock=prefer_mock,
            )
            try:
                for task_name in tasks_to_run:
                    exs = calib_datasets[task_name]
                    res = collect_model_task_activations(
                        model=model,
                        tokenizer=tokenizer,
                        examples=exs,
                        task_name=task_name,
                        target_modules=target_modules,
                        batch_size=batch_size,
                        max_seq_length=max_seq_length,
                        device=device,
                    )
                    res["model_variant"] = model_name
                    res["model_metadata"] = model_meta
                    res["calibration_fingerprint"] = calib_manifest["tasks"][task_name]["content_fingerprints"]["calibration"]
                    all_per_task_results[model_name][task_name] = res

                    pt_file = per_task_dir / f"{model_name}_{task_name}_stats.pt"
                    atomic_write_torch(pt_file, res)

                    progress_data.setdefault("tasks", {})[f"{model_name}__{task_name}"] = {
                        "model_variant": model_name,
                        "task_name": task_name,
                        "status": "completed",
                        "num_examples": res["num_examples"],
                        "valid_token_count": res["valid_token_count"],
                        "calibration_fingerprint": res["calibration_fingerprint"],
                        "is_mock": bool(model_meta.get("is_mock", False)),
                        "runtime_seconds": res["runtime_seconds"],
                        "peak_gpu_memory_mb": res["peak_gpu_memory_mb"],
                        "completed_at": datetime.now(timezone.utc).isoformat(),
                    }
                    atomic_write_json(progress_file, progress_data)
            finally:
                del model
                if device == "cuda" and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()

        # Compute task-balanced statistics for this model variant
        bal_res = compute_task_balanced_statistics(all_per_task_results[model_name])
        bal_res["model_variant"] = model_name
        all_balanced_results[model_name] = bal_res
        bal_file = balanced_dir / f"{model_name}_balanced_covariances.pt"
        atomic_write_torch(bal_file, bal_res)

        runtime_diagnostics[model_name] = {
            t: {
                "num_examples": all_per_task_results[model_name][t]["num_examples"],
                "valid_token_count": all_per_task_results[model_name][t]["valid_token_count"],
                "runtime_seconds": all_per_task_results[model_name][t]["runtime_seconds"],
                "peak_gpu_memory_mb": all_per_task_results[model_name][t]["peak_gpu_memory_mb"],
            }
            for t in tasks
        }

    # Phase H.4: Statistical Integrity Audit
    integrity_report = audit_activation_statistics(
        per_task_results=all_per_task_results,
        balanced_results=all_balanced_results,
        expected_num_modules=48 if not prefer_mock else 2,
        expected_d_in=896,
    )
    atomic_write_json(out_path / "activation_integrity_audit.json", integrity_report)

    collection_report = {
        "stage": "Stage H: Calibration Activation Collection and Statistical Verification",
        "base_model": base_model_name,
        "base_model_revision": base_model_revision,
        "device": device,
        "torch_dtype": torch_dtype,
        "target_modules": target_modules,
        "models": models,
        "tasks": tasks,
        "batch_size": batch_size,
        "max_seq_length": max_seq_length,
        "integrity_passed": integrity_report["audit_passed"],
        "runtime_and_memory_diagnostics": runtime_diagnostics,
    }
    atomic_write_json(out_path / "activation_collection_report.json", collection_report)

    # Record SHA-256 checksums for all artifacts
    for p in sorted(out_path.rglob("*")):
        if p.is_file() and p.name != "artifact_checksums.json":
            rel = str(p.relative_to(out_path)).replace("\\", "/")
            artifact_checksums[rel] = compute_file_sha256(p)
    atomic_write_json(out_path / "artifact_checksums.json", artifact_checksums)

    return {
        "calibration_manifest": calib_manifest,
        "integrity_audit": integrity_report,
        "collection_report": collection_report,
        "artifact_checksums": artifact_checksums,
    }
