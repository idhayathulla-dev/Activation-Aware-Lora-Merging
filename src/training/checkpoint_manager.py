"""
Checkpoint Manager: Saves adapter checkpoints adhering strictly to PEFT standard structure.

Artifacts saved:
- adapter_config.json
- adapter_model.safetensors
- training_metadata.json
- training_log.json
- validation_metrics.json
"""

import json
from pathlib import Path
from typing import Any, Dict, Optional
import torch


def save_adapter_checkpoint(
    output_dir: str,
    adapter_state_dict: Dict[str, torch.Tensor],
    lora_config: Dict[str, Any],
    base_model_name: str,
    training_metadata: Dict[str, Any],
    training_log: Dict[str, Any],
    validation_metrics: Dict[str, Any]
) -> Path:
    """
    Saves adapter checkpoint in standard PEFT format alongside complete audit metadata.
    """
    save_path = Path(output_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    # 1. Standard PEFT adapter_config.json
    peft_config = {
        "base_model_name_or_path": base_model_name,
        "peft_type": "LORA",
        "task_type": lora_config.get("task_type", "CAUSAL_LM"),
        "r": lora_config.get("rank", lora_config.get("r", 8)),
        "lora_alpha": lora_config.get("alpha", lora_config.get("lora_alpha", 16)),
        "lora_dropout": lora_config.get("dropout", lora_config.get("lora_dropout", 0.05)),
        "target_modules": lora_config.get("target_modules", ["q_proj", "v_proj"]),
        "bias": lora_config.get("bias", "none"),
        "auto_mapping": None
    }
    with open(save_path / "adapter_config.json", "w", encoding="utf-8") as f:
        json.dump(peft_config, f, indent=2)

    # 2. Adapter model weights (safetensors preferred, fallback to bin)
    saved_weights = False
    weights_path = save_path / "adapter_model.safetensors"
    try:
        from safetensors.torch import save_file
        # Ensure contiguous cpu tensors
        clean_state_dict = {
            k: v.contiguous().cpu() for k, v in adapter_state_dict.items()
        }
        save_file(clean_state_dict, str(weights_path))
        saved_weights = True
    except ImportError:
        pass

    if not saved_weights:
        weights_path = save_path / "adapter_model.bin"
        torch.save(adapter_state_dict, str(weights_path))

    # Compute cryptographic SHA-256 of saved weights file
    import hashlib
    sha256_hash = hashlib.sha256()
    with open(weights_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            sha256_hash.update(chunk)
    adapter_sha256 = sha256_hash.hexdigest()
    training_metadata["adapter_sha256"] = adapter_sha256

    # 3. training_metadata.json
    with open(save_path / "training_metadata.json", "w", encoding="utf-8") as f:
        json.dump(training_metadata, f, indent=2)

    # 4. training_log.json & loss_curve.json
    with open(save_path / "training_log.json", "w", encoding="utf-8") as f:
        json.dump(training_log, f, indent=2)
    with open(save_path / "loss_curve.json", "w", encoding="utf-8") as f:
        json.dump(training_log, f, indent=2)

    # 5. validation_metrics.json
    with open(save_path / "validation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(validation_metrics, f, indent=2)

    return save_path


def load_adapter_checkpoint(checkpoint_dir: str) -> Dict[str, Any]:
    """
    Loads and inspects an adapter checkpoint directory.
    """
    path = Path(checkpoint_dir)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint directory does not exist: {checkpoint_dir}")

    config_path = path / "adapter_config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing adapter_config.json in {checkpoint_dir}")

    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    # Load weights
    safetensors_path = path / "adapter_model.safetensors"
    bin_path = path / "adapter_model.bin"

    if safetensors_path.exists():
        from safetensors.torch import load_file
        state_dict = load_file(str(safetensors_path))
    elif bin_path.exists():
        state_dict = torch.load(str(bin_path), map_location="cpu")
    else:
        raise FileNotFoundError(f"No adapter weight file found in {checkpoint_dir}")

    # Load metadata if exists
    meta_path = path / "training_metadata.json"
    meta = {}
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

    return {
        "config": config,
        "state_dict": state_dict,
        "metadata": meta,
        "directory": str(path)
    }


def load_adapter_weights_into_model(
    model: torch.nn.Module,
    state_dict: Dict[str, torch.Tensor],
    lora_modules: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Robustly loads adapter state_dict into either a PeftModel or a StandaloneLoRALinear-injected model.
    Handles PEFT '.default.' names, 'base_model.model.' prefixes, and flat module targets.
    Returns diagnostics with:
      - injected_modules_count
      - loaded_tensors_count
      - abs_weight_sum
      - missing_keys
      - unexpected_keys
    """
    diagnostics = {
        "is_peft": hasattr(model, "peft_config"),
        "loaded_tensors_count": 0,
        "abs_weight_sum": 0.0,
        "missing_keys": [],
        "unexpected_keys": [],
        "injected_modules_count": 0
    }

    # 1. Official PEFT model loading via set_peft_model_state_dict
    if hasattr(model, "peft_config"):
        try:
            from peft import set_peft_model_state_dict
            incompatible = set_peft_model_state_dict(model, state_dict)
            diagnostics["loaded_tensors_count"] = len(state_dict)
            diagnostics["abs_weight_sum"] = float(sum(
                p.abs().sum().item() for n, p in model.named_parameters() if "lora_" in n
            ))
            peft_mods = [m for n, m in model.named_modules() if "lora_" in n and hasattr(m, "weight")]
            diagnostics["injected_modules_count"] = len(peft_mods) // 2
            if hasattr(incompatible, "missing_keys"):
                diagnostics["missing_keys"] = incompatible.missing_keys
            if hasattr(incompatible, "unexpected_keys"):
                diagnostics["unexpected_keys"] = incompatible.unexpected_keys
            return diagnostics
        except Exception:
            pass

    # 2. General parameter key mapping for StandaloneLoRALinear or manual PEFT
    target_params = dict(model.named_parameters())
    target_keys = set(target_params.keys())
    mapped_sd = {}

    for k, v in state_dict.items():
        matched_target = None
        if k in target_keys:
            matched_target = k
        elif k.startswith("base_model.model.") and k[len("base_model.model."):] in target_keys:
            matched_target = k[len("base_model.model."):]
        elif f"base_model.model.{k}" in target_keys:
            matched_target = f"base_model.model.{k}"
        elif k.replace(".lora_A.", ".lora_A.default.") in target_keys:
            matched_target = k.replace(".lora_A.", ".lora_A.default.")
        elif k.replace(".lora_B.", ".lora_B.default.") in target_keys:
            matched_target = k.replace(".lora_B.", ".lora_B.default.")
        elif k.startswith("base_model.model."):
            stripped = k[len("base_model.model."):]
            if stripped.replace(".lora_A.", ".lora_A.default.") in target_keys:
                matched_target = stripped.replace(".lora_A.", ".lora_A.default.")
            elif stripped.replace(".lora_B.", ".lora_B.default.") in target_keys:
                matched_target = stripped.replace(".lora_B.", ".lora_B.default.")

        # Fallback for mock models or flat module structures
        if matched_target is None:
            for target in ["q_proj", "v_proj"]:
                for ab in ["lora_A", "lora_B"]:
                    sub = f"{target}.{ab}.weight"
                    if sub in target_keys and k.endswith(sub):
                        matched_target = sub
                        break

        if matched_target is not None:
            if matched_target in target_params and target_params[matched_target].shape == v.shape:
                mapped_sd[matched_target] = v

    incompatible = model.load_state_dict(mapped_sd, strict=False)
    diagnostics["loaded_tensors_count"] = len(mapped_sd)
    diagnostics["abs_weight_sum"] = float(sum(
        p.abs().sum().item() for n, p in model.named_parameters() if "lora_" in n
    ))

    # Count injected modules
    if lora_modules:
        diagnostics["injected_modules_count"] = len(lora_modules)
    else:
        standalone_mods = [m for m in model.modules() if type(m).__name__ == "StandaloneLoRALinear"]
        if standalone_mods:
            diagnostics["injected_modules_count"] = len(standalone_mods)
        else:
            diagnostics["injected_modules_count"] = len(mapped_sd) // 2

    if hasattr(incompatible, "missing_keys"):
        diagnostics["missing_keys"] = incompatible.missing_keys
    if hasattr(incompatible, "unexpected_keys"):
        diagnostics["unexpected_keys"] = incompatible.unexpected_keys

    return diagnostics
