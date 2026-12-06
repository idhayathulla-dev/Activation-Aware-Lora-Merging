"""
Cross-Task Evaluation Engine for Activation-Distribution-Aware LoRA Merging.

Evaluates base model and all task-specific LoRA adapters across all benchmark tasks.
Produces reproducible per-example prediction logs, aggregate accuracy metrics,
cross-task evaluation matrices (JSON and Markdown), and provenance manifests.
"""

import gc
import json
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch
from tqdm import tqdm

from src.dataset_loader import load_task_dataset, resolve_dataset_commit, PINNED_RESOLVED_COMMITS
from src.data_preprocessing import extract_prompt_and_target
from src.evaluation.answer_extractors import (
    extract_prediction,
    compute_metric,
    normalize_numeric_string
)
from src.model_loader import load_model_and_tokenizer
from src.training.lora_trainer import LoRAConfig, inject_lora_into_model
from src.training.checkpoint_manager import load_adapter_checkpoint, load_adapter_weights_into_model


TASK_MAX_NEW_TOKENS = {
    "boolq": 16,
    "gsm8k": 256,
    "arc_easy": 32,
    "ai2_arc": 32
}

DEFAULT_CHECKPOINT_INTERVAL = 50


def atomic_write_text(target_path: Union[str, Path], content: str) -> None:
    """Writes text to a temporary file in the same directory and atomically replaces target_path."""
    target = Path(target_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(target.parent),
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(content)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(str(tmp_path), str(target))
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def atomic_write_json(target_path: Union[str, Path], data: Any, indent: int = 2) -> None:
    """Serializes JSON and writes atomically via temp file + os.replace."""
    serialized = json.dumps(data, indent=indent)
    atomic_write_text(target_path, serialized)


def build_evaluation_config(
    base_model_name: str,
    base_model_revision: str,
    torch_dtype: Optional[str],
    mode: str,
    prefer_mock: bool,
    limit: Optional[int]
) -> Dict[str, Any]:
    """Constructs canonical evaluation configuration metadata for compatibility checks."""
    return {
        "base_model": base_model_name,
        "base_model_revision": base_model_revision,
        "torch_dtype": torch_dtype,
        "mode": mode,
        "prefer_mock": bool(prefer_mock),
        "limit": limit,
        "do_sample": False,
        "temperature": 0.0,
        "max_new_tokens": dict(TASK_MAX_NEW_TOKENS)
    }


def validate_prediction_file(
    pred_file: Path,
    model_name: str,
    task_name: str,
    expected_count: int,
    expected_fingerprint: str,
    expected_eval_config: Dict[str, Any],
    progress_entry: Optional[Dict[str, Any]] = None
) -> Tuple[bool, Optional[Dict[str, Any]], str]:
    """
    Validates an existing prediction JSON file before allowing resume skip.

    Checks:
      1. Valid JSON structure with required top-level keys and prediction list
      2. Correct model_variant and task_name
      3. Exact prediction count matching expected_count and metrics.total
      4. Matching dataset_fingerprint (when present in file or progress_entry)
      5. Compatible model_metadata.is_mock and evaluation_config
    """
    if not pred_file.exists():
        return False, None, "Prediction file does not exist"

    try:
        with open(pred_file, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        return False, None, f"Corrupted or unreadable JSON: {e}"

    if not isinstance(data, dict):
        return False, None, "Prediction JSON root is not an object"

    required_keys = {"model_variant", "task_name", "model_metadata", "metrics", "predictions"}
    missing = required_keys - set(data.keys())
    if missing:
        return False, None, f"Missing required keys: {sorted(missing)}"

    if data.get("model_variant") != model_name:
        return False, None, f"Model variant mismatch: expected '{model_name}', got '{data.get('model_variant')}'"

    if data.get("task_name") != task_name:
        return False, None, f"Task name mismatch: expected '{task_name}', got '{data.get('task_name')}'"

    metrics = data.get("metrics")
    predictions = data.get("predictions")
    if not isinstance(metrics, dict) or not isinstance(predictions, list):
        return False, None, "Invalid 'metrics' or 'predictions' field types"

    for req_metric in ("accuracy", "total", "correct", "extraction_rate"):
        if req_metric not in metrics:
            return False, None, f"Missing metric '{req_metric}' in metrics"

    if len(predictions) != expected_count:
        return False, None, f"Prediction count mismatch: expected {expected_count}, got {len(predictions)}"

    if metrics.get("total") != expected_count:
        return False, None, f"metrics.total mismatch: expected {expected_count}, got {metrics.get('total')}"

    for idx, item in enumerate(predictions):
        if not isinstance(item, dict) or "example_id" not in item or "is_correct" not in item:
            return False, None, f"Invalid prediction record at index {idx}"

    # Check mock/real consistency
    model_meta = data.get("model_metadata", {})
    if not isinstance(model_meta, dict):
        return False, None, "Invalid 'model_metadata' type"
    file_is_mock = bool(model_meta.get("is_mock", False))
    expected_is_mock = bool(expected_eval_config.get("prefer_mock", False))
    if file_is_mock != expected_is_mock:
        return False, None, f"Model mock mode mismatch: expected is_mock={expected_is_mock}, got {file_is_mock}"

    # Check dataset fingerprint if recorded in prediction file or progress entry
    file_fp = data.get("dataset_fingerprint")
    if file_fp is not None and file_fp != expected_fingerprint:
        return False, None, f"Dataset fingerprint mismatch in prediction file: expected '{expected_fingerprint}', got '{file_fp}'"

    if progress_entry is not None:
        prog_fp = progress_entry.get("dataset_fingerprint")
        if prog_fp is not None and prog_fp != expected_fingerprint:
            return False, None, f"Dataset fingerprint mismatch in progress.json: expected '{expected_fingerprint}', got '{prog_fp}'"

    # Check evaluation config compatibility if recorded
    recorded_cfg = data.get("evaluation_config") or (progress_entry.get("evaluation_config") if progress_entry else None)
    if isinstance(recorded_cfg, dict):
        for key in ("base_model", "torch_dtype", "mode", "limit", "do_sample", "temperature"):
            if key in recorded_cfg and recorded_cfg.get(key) != expected_eval_config.get(key):
                return False, None, f"Evaluation config mismatch on '{key}': expected {expected_eval_config.get(key)!r}, got {recorded_cfg.get(key)!r}"
        rec_tokens = recorded_cfg.get("max_new_tokens")
        if isinstance(rec_tokens, dict):
            if rec_tokens.get(task_name) != TASK_MAX_NEW_TOKENS.get(task_name):
                return False, None, f"max_new_tokens mismatch for '{task_name}'"

    return True, data, "Valid"


def validate_checkpoint_file(
    ckpt_file: Path,
    model_name: str,
    task_name: str,
    expected_total: int,
    expected_fingerprint: str,
    expected_eval_config: Dict[str, Any],
    eval_subset: List[Dict[str, Any]],
    progress_entry: Optional[Dict[str, Any]] = None
) -> Tuple[bool, Optional[Dict[str, Any]], str]:
    """
    Validates an example-level checkpoint JSON file before resuming from it.

    Checks:
      1. Valid JSON object with required checkpoint fields
      2. Correct model_variant, task_name, and total_examples == expected_total
      3. Strict dataset_fingerprint match (and progress_entry match if present)
      4. Compatible model_metadata.is_mock and evaluation_config
      5. Consistent completed_count, last_completed_index, and sequential example_ids
    """
    if not ckpt_file.exists():
        return False, None, "Checkpoint file does not exist"

    try:
        with open(ckpt_file, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        return False, None, f"Corrupted or unreadable checkpoint JSON: {e}"

    if not isinstance(data, dict):
        return False, None, "Checkpoint JSON root is not an object"

    required_keys = {
        "model_variant",
        "task_name",
        "dataset_fingerprint",
        "evaluation_config",
        "model_metadata",
        "total_examples",
        "completed_count",
        "last_completed_index",
        "predictions"
    }
    missing = required_keys - set(data.keys())
    if missing:
        return False, None, f"Checkpoint missing required keys: {sorted(missing)}"

    if data.get("model_variant") != model_name:
        return False, None, f"Checkpoint model_variant mismatch: expected '{model_name}', got '{data.get('model_variant')}'"

    if data.get("task_name") != task_name:
        return False, None, f"Checkpoint task_name mismatch: expected '{task_name}', got '{data.get('task_name')}'"

    if data.get("total_examples") != expected_total:
        return False, None, f"Checkpoint total_examples mismatch: expected {expected_total}, got {data.get('total_examples')}"

    if data.get("dataset_fingerprint") != expected_fingerprint:
        return False, None, f"Checkpoint dataset_fingerprint mismatch: expected '{expected_fingerprint}', got '{data.get('dataset_fingerprint')}'"

    if progress_entry is not None:
        prog_fp = progress_entry.get("dataset_fingerprint")
        if prog_fp is not None and prog_fp != expected_fingerprint:
            return False, None, f"Progress manifest fingerprint mismatch: expected '{expected_fingerprint}', got '{prog_fp}'"

    model_meta = data.get("model_metadata", {})
    if not isinstance(model_meta, dict):
        return False, None, "Invalid checkpoint model_metadata type"
    file_is_mock = bool(model_meta.get("is_mock", False))
    expected_is_mock = bool(expected_eval_config.get("prefer_mock", False))
    if file_is_mock != expected_is_mock:
        return False, None, f"Checkpoint mock mode mismatch: expected is_mock={expected_is_mock}, got {file_is_mock}"

    recorded_cfg = data.get("evaluation_config")
    if not isinstance(recorded_cfg, dict):
        return False, None, "Invalid checkpoint evaluation_config"
    for key in ("base_model", "torch_dtype", "mode", "limit", "do_sample", "temperature"):
        if recorded_cfg.get(key) != expected_eval_config.get(key):
            return False, None, f"Checkpoint config mismatch on '{key}': expected {expected_eval_config.get(key)!r}, got {recorded_cfg.get(key)!r}"
    rec_tokens = recorded_cfg.get("max_new_tokens")
    if not isinstance(rec_tokens, dict) or rec_tokens.get(task_name) != TASK_MAX_NEW_TOKENS.get(task_name):
        return False, None, f"Checkpoint max_new_tokens mismatch for '{task_name}'"

    predictions = data.get("predictions")
    if not isinstance(predictions, list):
        return False, None, "Checkpoint 'predictions' is not a list"

    completed_count = data.get("completed_count")
    last_idx = data.get("last_completed_index")
    if not isinstance(completed_count, int) or completed_count <= 0 or completed_count >= expected_total:
        return False, None, f"Invalid checkpoint completed_count: {completed_count} (expected 1..{expected_total - 1})"
    if len(predictions) != completed_count:
        return False, None, f"Checkpoint prediction count mismatch: len(predictions)={len(predictions)} != completed_count={completed_count}"
    if last_idx != completed_count - 1:
        return False, None, f"Checkpoint last_completed_index mismatch: {last_idx} != {completed_count - 1}"

    for idx, item in enumerate(predictions):
        if not isinstance(item, dict) or "example_id" not in item or "is_correct" not in item:
            return False, None, f"Invalid prediction record in checkpoint at index {idx}"
        expected_id = str(eval_subset[idx].get("id", f"{task_name}_{idx}"))
        if item.get("example_id") != expected_id:
            return False, None, f"Checkpoint example_id mismatch at index {idx}: expected '{expected_id}', got '{item.get('example_id')}'"

    return True, data, "Valid"


def generate_greedy(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    max_new_tokens: int = 32,
    pad_token_id: Optional[int] = None,
    eos_token_id: Optional[int] = None
) -> torch.Tensor:
    """
    Executes strictly deterministic greedy decoding (do_sample=False, temperature=0.0).
    Uses native Hugging Face generate() if available, otherwise runs an autoregressive loop.
    """
    if hasattr(model, "generate"):
        return model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad_token_id,
            eos_token_id=eos_token_id
        )

    # Autoregressive greedy loop fallback for mock / custom modules
    curr_ids = input_ids.clone()
    for _ in range(max_new_tokens):
        with torch.no_grad():
            out = model(curr_ids)
        next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        curr_ids = torch.cat([curr_ids, next_token], dim=-1)
        if eos_token_id is not None and (next_token == eos_token_id).all():
            break
    return curr_ids


def load_evaluation_model(
    model_variant: str,
    base_model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
    adapters_dir: str = "artifacts/adapters",
    device: str = "cpu",
    torch_dtype: Optional[str] = "float32",
    prefer_mock: bool = False
) -> Tuple[torch.nn.Module, Any, Dict[str, Any]]:
    """
    Loads model variant for evaluation:
      - 'base': raw Qwen base model without adapter
      - 'boolq' / 'gsm8k' / 'arc_easy': base model with attached trained LoRA adapter
    """
    # 1. Load fresh base model and tokenizer
    base_model, tokenizer, meta = load_model_and_tokenizer(
        model_name_or_path=base_model_name,
        device=device,
        torch_dtype=torch_dtype,
        prefer_mock=prefer_mock
    )

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # If base model requested, return immediately in eval mode
    if model_variant.lower() in ["base", "base_model"]:
        base_model.eval()
        return base_model, tokenizer, {"model_variant": "base", "is_mock": meta.get("is_mock", False)}

    # 2. Attach adapter
    task_name = model_variant.lower()
    adapter_path = Path(adapters_dir) / task_name
    if not adapter_path.exists():
        raise FileNotFoundError(f"Adapter checkpoint directory not found for '{task_name}' at: {adapter_path}")

    is_mock = meta.get("is_mock", False)
    adapter_model = None
    diag = {}

    if not is_mock:
        try:
            from peft import PeftModel
            adapter_model = PeftModel.from_pretrained(
                base_model,
                str(adapter_path),
                torch_dtype=torch.float32 if torch_dtype == "float32" else None
            )
            if hasattr(adapter_model, "set_adapter"):
                adapter_model.set_adapter("default")
            if hasattr(adapter_model, "enable_adapters"):
                adapter_model.enable_adapters()
            abs_sum = float(sum(p.abs().sum().item() for n, p in adapter_model.named_parameters() if "lora_" in n))
            diag = {
                "loader": "peft_pretrained",
                "abs_weight_sum": abs_sum,
                "loaded_tensors_count": sum(1 for n, _ in adapter_model.named_parameters() if "lora_" in n)
            }
        except Exception as peft_err:
            adapter_model = None

    if adapter_model is None:
        # StandaloneLoRALinear fallback
        ckpt = load_adapter_checkpoint(str(adapter_path))
        cfg_dict = ckpt.get("config", {})
        lora_cfg = LoRAConfig(
            rank=cfg_dict.get("r", 8),
            alpha=cfg_dict.get("lora_alpha", 16),
            target_modules=cfg_dict.get("target_modules", ["q_proj", "v_proj"])
        )
        adapter_model, lora_mods = inject_lora_into_model(base_model, lora_cfg, force_standalone=True)
        diag = load_adapter_weights_into_model(adapter_model, ckpt["state_dict"], lora_mods)
        diag["loader"] = "standalone_injected"

    adapter_model.eval()
    meta_info = {
        "model_variant": task_name,
        "adapter_dir": str(adapter_path),
        "is_mock": is_mock,
        "diagnostics": diag
    }
    return adapter_model, tokenizer, meta_info


class ModelEvaluator:
    """Evaluates causal LM model variants on standardized benchmark tasks."""

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer: Any,
        device: str = "cpu"
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.model.eval()

    def evaluate_task(
        self,
        task_name: str,
        examples: List[Dict[str, Any]],
        max_samples: Optional[int] = None,
        batch_size: int = 1,
        initial_predictions: Optional[List[Dict[str, Any]]] = None,
        checkpoint_callback: Optional[Callable[[List[Dict[str, Any]], int, int], None]] = None,
        checkpoint_interval: int = DEFAULT_CHECKPOINT_INTERVAL
    ) -> Dict[str, Any]:
        """
        Evaluates the model on a task evaluation split.
        Supports resuming from initial_predictions and invoking checkpoint_callback
        after every checkpoint_interval completed examples.
        Returns aggregate metrics and per-example prediction records.
        """
        eval_subset = examples[:max_samples] if max_samples is not None else examples
        max_new_tokens = TASK_MAX_NEW_TOKENS.get(task_name.lower(), 32)

        predictions_log: List[Dict[str, Any]] = list(initial_predictions) if initial_predictions else []
        start_idx = len(predictions_log)
        correct_count = sum(1 for p in predictions_log if p.get("is_correct"))
        extracted_count = sum(1 for p in predictions_log if p.get("is_extracted"))
        start_time = time.time()

        for idx in range(start_idx, len(eval_subset)):
            ex = eval_subset[idx]
            ex_id = str(ex.get("id", f"{task_name}_{idx}"))
            prompt, target_text, raw_eval_target = extract_prompt_and_target(ex, task_name)

            # Tokenize prompt
            tokens = self.tokenizer(prompt, return_tensors="pt")
            if self.device == "cuda" and torch.cuda.is_available():
                tokens = {k: v.cuda() for k, v in tokens.items()}

            input_ids = tokens["input_ids"]
            attention_mask = tokens.get("attention_mask")
            input_len = input_ids.shape[-1]

            with torch.no_grad():
                generated_ids = generate_greedy(
                    model=self.model,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=max_new_tokens,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id
                )

            # Decode only newly generated tokens
            new_tokens = generated_ids[0, input_len:]
            raw_generation = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

            # Answer extraction
            extracted = extract_prediction(raw_generation, task_name)
            is_extracted = (extracted is not None)
            if is_extracted:
                extracted_count += 1

            is_correct = compute_metric(
                prediction=extracted,
                ground_truth=raw_eval_target,
                task_name=task_name
            )
            if is_correct:
                correct_count += 1

            predictions_log.append({
                "example_id": ex_id,
                "prompt": prompt,
                "ground_truth": str(raw_eval_target),
                "raw_generated_text": raw_generation,
                "extracted_prediction": extracted,
                "is_extracted": is_extracted,
                "is_correct": bool(is_correct)
            })

            completed_count = idx + 1
            if (
                checkpoint_callback is not None
                and checkpoint_interval > 0
                and (completed_count % checkpoint_interval == 0)
                and completed_count < len(eval_subset)
            ):
                checkpoint_callback(predictions_log, completed_count, len(eval_subset))

        runtime = time.time() - start_time
        total_eval = len(eval_subset)
        accuracy = (correct_count / total_eval) if total_eval > 0 else 0.0
        extract_rate = (extracted_count / total_eval) if total_eval > 0 else 0.0

        return {
            "task_name": task_name,
            "total_examples": total_eval,
            "correct_examples": correct_count,
            "accuracy": round(accuracy, 4),
            "extracted_count": extracted_count,
            "unextracted_count": total_eval - extracted_count,
            "extraction_rate": round(extract_rate, 4),
            "runtime_seconds": round(runtime, 2),
            "predictions": predictions_log
        }


def _load_progress_manifest(
    progress_file: Path,
    base_model_name: str,
    eval_config: Dict[str, Any]
) -> Dict[str, Any]:
    """Loads existing progress.json if valid, otherwise returns a fresh manifest structure."""
    if progress_file.exists():
        try:
            with open(progress_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and isinstance(data.get("tasks"), dict):
                return data
        except Exception as e:
            print(f"  [Warning] Could not read existing progress.json ({e}); starting fresh progress tracking.")
    return {
        "experiment_name": "cross_task_evaluation",
        "base_model": base_model_name,
        "evaluation_config": eval_config,
        "tasks": {}
    }


def _record_progress_entry(
    progress_data: Dict[str, Any],
    progress_file: Path,
    model_name: str,
    task_name: str,
    prediction_count: int,
    accuracy: float,
    extraction_rate: float,
    runtime_seconds: float,
    dataset_fingerprint: str,
    base_model_name: str,
    base_model_revision: str,
    eval_config: Dict[str, Any],
    status: str = "completed",
    total_examples: Optional[int] = None,
    last_completed_index: Optional[int] = None
) -> None:
    """Updates progress.json atomically after a checkpoint or completed model-task evaluation."""
    key = f"{model_name}__{task_name}"
    total_ex = total_examples if total_examples is not None else prediction_count
    last_idx = last_completed_index if last_completed_index is not None else (prediction_count - 1)
    now_iso = datetime.now(timezone.utc).isoformat()
    progress_data["base_model"] = base_model_name
    progress_data["evaluation_config"] = eval_config
    entry = {
        "model_variant": model_name,
        "task_name": task_name,
        "status": status,
        "prediction_count": prediction_count,
        "completed_examples": prediction_count,
        "total_examples": total_ex,
        "last_completed_index": last_idx,
        "accuracy": accuracy,
        "extraction_rate": extraction_rate,
        "runtime_seconds": runtime_seconds,
        "dataset_fingerprint": dataset_fingerprint,
        "base_model": base_model_name,
        "base_model_revision": base_model_revision,
        "evaluation_config": eval_config,
        "updated_at": now_iso
    }
    if status == "completed":
        entry["completed_at"] = now_iso
    progress_data.setdefault("tasks", {})[key] = entry
    atomic_write_json(progress_file, progress_data)


def run_cross_task_evaluation(
    models: List[str] = ["base", "boolq", "gsm8k", "arc_easy"],
    tasks: List[str] = ["boolq", "gsm8k", "arc_easy"],
    base_model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
    adapters_dir: str = "artifacts/adapters",
    output_dir: str = "artifacts/evaluation",
    device: str = "cpu",
    torch_dtype: Optional[str] = "float32",
    prefer_mock: bool = False,
    mode: str = "final",
    allow_synthetic: bool = False,
    require_real_huggingface_data: bool = True,
    limit: Optional[int] = None,
    resume: bool = False,
    base_model_revision: str = "main",
    checkpoint_interval: int = DEFAULT_CHECKPOINT_INTERVAL
) -> Dict[str, Any]:
    """
    Executes cross-task evaluation of every model variant across every benchmark task.
    Supports task-level and example-level resume (--resume), atomic artifact writes,
    and progress tracking.
    Saves predictions, evaluation matrix JSON, Markdown summary table, and reproducibility manifest.
    """
    out_path = Path(output_dir)
    pred_path = out_path / "predictions"
    ckpt_dir = out_path / "checkpoints"
    pred_path.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    progress_file = out_path / "progress.json"

    eval_config = build_evaluation_config(
        base_model_name=base_model_name,
        base_model_revision=base_model_revision,
        torch_dtype=torch_dtype,
        mode=mode,
        prefer_mock=prefer_mock,
        limit=limit
    )

    print("=" * 70)
    print(" CROSS-TASK BENCHMARK EVALUATION PIPELINE ")
    print("=" * 70)
    print(f"Models to Evaluate : {models}")
    print(f"Tasks to Evaluate  : {tasks}")
    print(f"Hardware Device    : {device}")
    print(f"Torch Precision    : {torch_dtype}")
    print(f"Sample Limit       : {limit if limit is not None else 'Full evaluation split'}")
    print(f"Execution Mode     : {mode}")
    print(f"Resume Mode        : {resume}")

    # 1. Load evaluation splits for all tasks up front
    eval_datasets: Dict[str, List[Dict[str, Any]]] = {}
    task_metadata: Dict[str, Any] = {}

    for t in tasks:
        print(f"\n[Data Loading] Loading evaluation split for task '{t}'...")
        splits, meta = load_task_dataset(
            task_name=t,
            use_mock=prefer_mock,
            mode=mode,
            allow_synthetic=allow_synthetic,
            require_real_huggingface_data=require_real_huggingface_data
        )
        eval_examples = splits.get("evaluation", [])
        if not eval_examples:
            raise ValueError(f"No evaluation partition found for task '{t}'!")
        eval_datasets[t] = eval_examples
        task_metadata[t] = {
            "dataset_name": meta.get("dataset_name"),
            "dataset_revision": meta.get("dataset_revision"),
            "eval_split_size": len(eval_examples),
            "content_fingerprint": meta.get("content_fingerprints", {}).get("evaluation", "unknown")
        }
        print(f"  Loaded {len(eval_examples)} evaluation examples (SHA-256: {task_metadata[t]['content_fingerprint'][:16]}...)")

    # Initialize or load progress.json
    if resume:
        progress_data = _load_progress_manifest(progress_file, base_model_name, eval_config)
    else:
        progress_data = {
            "experiment_name": "cross_task_evaluation",
            "base_model": base_model_name,
            "evaluation_config": eval_config,
            "tasks": {}
        }

    # 2. Iterate through each model variant
    evaluation_matrix: Dict[str, Dict[str, float]] = {m: {} for m in models}
    detailed_metrics: Dict[str, Dict[str, Any]] = {m: {} for m in models}

    for model_name in models:
        print("\n" + "-" * 70)
        print(f"EVALUATING MODEL VARIANT: {model_name.upper()}")
        print("-" * 70)

        # First check which tasks can be skipped or resumed from example-level checkpoint
        tasks_to_run: List[str] = []
        resumed_checkpoints: Dict[str, List[Dict[str, Any]]] = {}
        for task_name in tasks:
            task_examples = eval_datasets[task_name]
            expected_count = min(len(task_examples), limit) if limit is not None else len(task_examples)
            expected_fp = task_metadata[task_name]["content_fingerprint"]
            pred_file = pred_path / f"{model_name}_{task_name}_predictions.json"
            ckpt_file = ckpt_dir / f"{model_name}_{task_name}_checkpoint.json"
            prog_entry = progress_data.get("tasks", {}).get(f"{model_name}__{task_name}")

            if resume:
                is_valid, existing_data, reason = validate_prediction_file(
                    pred_file=pred_file,
                    model_name=model_name,
                    task_name=task_name,
                    expected_count=expected_count,
                    expected_fingerprint=expected_fp,
                    expected_eval_config=eval_config,
                    progress_entry=prog_entry
                )
                if is_valid and existing_data is not None:
                    m_info = existing_data["metrics"]
                    acc = float(m_info["accuracy"])
                    ext_rate = float(m_info["extraction_rate"])
                    runtime_sec = float(
                        m_info.get(
                            "runtime_seconds",
                            prog_entry.get("runtime_seconds", 0.0) if prog_entry else 0.0
                        )
                    )
                    evaluation_matrix[model_name][task_name] = acc
                    detailed_metrics[model_name][task_name] = {
                        "accuracy": acc,
                        "total": int(m_info["total"]),
                        "correct": int(m_info["correct"]),
                        "extraction_rate": ext_rate,
                        "runtime_seconds": runtime_sec,
                        "resumed_from_existing": True
                    }
                    print(
                        f"  --> [RESUME SKIP] [{task_name.upper()}]: Valid existing predictions "
                        f"({m_info['correct']}/{m_info['total']}, Acc: {acc:.4f})"
                    )
                    if prog_entry is None or prog_entry.get("status") != "completed":
                        _record_progress_entry(
                            progress_data=progress_data,
                            progress_file=progress_file,
                            model_name=model_name,
                            task_name=task_name,
                            prediction_count=int(m_info["total"]),
                            accuracy=acc,
                            extraction_rate=ext_rate,
                            runtime_seconds=runtime_sec,
                            dataset_fingerprint=expected_fp,
                            base_model_name=base_model_name,
                            base_model_revision=base_model_revision,
                            eval_config=eval_config,
                            status="completed",
                            total_examples=int(m_info["total"]),
                            last_completed_index=int(m_info["total"]) - 1
                        )
                    continue

                # Check for valid example-level checkpoint
                eval_subset = task_examples[:expected_count]
                ckpt_ok, ckpt_data, ckpt_reason = validate_checkpoint_file(
                    ckpt_file=ckpt_file,
                    model_name=model_name,
                    task_name=task_name,
                    expected_total=expected_count,
                    expected_fingerprint=expected_fp,
                    expected_eval_config=eval_config,
                    eval_subset=eval_subset,
                    progress_entry=prog_entry
                )
                if ckpt_ok and ckpt_data is not None:
                    resumed_preds = ckpt_data["predictions"]
                    resumed_checkpoints[task_name] = resumed_preds
                    print(
                        f"  --> [RESUME CHECKPOINT] [{task_name.upper()}]: Resuming from "
                        f"{len(resumed_preds)}/{expected_count} completed examples"
                    )
                else:
                    if ckpt_file.exists():
                        print(f"  --> [RESUME CHECKPOINT INVALID] [{task_name.upper()}]: {ckpt_reason}. Restarting from example 0.")
                    else:
                        print(f"  --> [RESUME RE-RUN] [{task_name.upper()}]: {reason}")

            tasks_to_run.append(task_name)

        if not tasks_to_run:
            print(f"  All tasks for '{model_name}' already completed and validated. Skipping model load.")
            continue

        # Load fresh model instance only when needed
        model, tokenizer, model_meta = load_evaluation_model(
            model_variant=model_name,
            base_model_name=base_model_name,
            adapters_dir=adapters_dir,
            device=device,
            torch_dtype=torch_dtype,
            prefer_mock=prefer_mock
        )
        evaluator = ModelEvaluator(model=model, tokenizer=tokenizer, device=device)

        try:
            for task_name in tasks_to_run:
                task_examples = eval_datasets[task_name]
                expected_count = min(len(task_examples), limit) if limit is not None else len(task_examples)
                expected_fp = task_metadata[task_name]["content_fingerprint"]
                ckpt_file = ckpt_dir / f"{model_name}_{task_name}_checkpoint.json"
                initial_preds = resumed_checkpoints.get(task_name)
                if initial_preds:
                    print(f"  --> Resuming [{task_name.upper()}] from example {len(initial_preds)}/{expected_count}...")
                else:
                    print(f"  --> Running on [{task_name.upper()}] ({expected_count} examples)...")

                task_start_ts = time.time()

                def _on_checkpoint(preds_snapshot: List[Dict[str, Any]], completed_cnt: int, total_cnt: int) -> None:
                    correct_so_far = sum(1 for p in preds_snapshot if p.get("is_correct"))
                    extracted_so_far = sum(1 for p in preds_snapshot if p.get("is_extracted"))
                    acc_so_far = round(correct_so_far / completed_cnt, 4) if completed_cnt > 0 else 0.0
                    ext_so_far = round(extracted_so_far / completed_cnt, 4) if completed_cnt > 0 else 0.0
                    elapsed = round(time.time() - task_start_ts, 2)
                    ckpt_payload = {
                        "model_variant": model_name,
                        "task_name": task_name,
                        "dataset_fingerprint": expected_fp,
                        "evaluation_config": eval_config,
                        "model_metadata": model_meta,
                        "total_examples": total_cnt,
                        "completed_count": completed_cnt,
                        "last_completed_index": completed_cnt - 1,
                        "predictions": preds_snapshot
                    }
                    atomic_write_json(ckpt_file, ckpt_payload)
                    _record_progress_entry(
                        progress_data=progress_data,
                        progress_file=progress_file,
                        model_name=model_name,
                        task_name=task_name,
                        prediction_count=completed_cnt,
                        accuracy=acc_so_far,
                        extraction_rate=ext_so_far,
                        runtime_seconds=elapsed,
                        dataset_fingerprint=expected_fp,
                        base_model_name=base_model_name,
                        base_model_revision=base_model_revision,
                        eval_config=eval_config,
                        status="in_progress",
                        total_examples=total_cnt,
                        last_completed_index=completed_cnt - 1
                    )
                    print(f"      [CHECKPOINT] Saved {completed_cnt}/{total_cnt} examples for {model_name}/{task_name}")

                res = evaluator.evaluate_task(
                    task_name=task_name,
                    examples=task_examples,
                    max_samples=limit,
                    initial_predictions=initial_preds,
                    checkpoint_callback=_on_checkpoint,
                    checkpoint_interval=checkpoint_interval
                )

                acc = res["accuracy"]
                evaluation_matrix[model_name][task_name] = acc
                detailed_metrics[model_name][task_name] = {
                    "accuracy": acc,
                    "total": res["total_examples"],
                    "correct": res["correct_examples"],
                    "extraction_rate": res["extraction_rate"],
                    "runtime_seconds": res["runtime_seconds"]
                }
                print(f"      Accuracy: {acc:.4f} ({res['correct_examples']}/{res['total_examples']}) | Extracted: {res['extraction_rate']*100:.1f}%")

                # Save per-example prediction artifacts atomically
                pred_file = pred_path / f"{model_name}_{task_name}_predictions.json"
                pred_payload = {
                    "model_variant": model_name,
                    "task_name": task_name,
                    "dataset_fingerprint": expected_fp,
                    "evaluation_config": eval_config,
                    "model_metadata": model_meta,
                    "metrics": {
                        "accuracy": acc,
                        "total": res["total_examples"],
                        "correct": res["correct_examples"],
                        "extraction_rate": res["extraction_rate"],
                        "runtime_seconds": res["runtime_seconds"]
                    },
                    "predictions": res["predictions"]
                }
                atomic_write_json(pred_file, pred_payload)

                # Update progress.json immediately after completed task
                _record_progress_entry(
                    progress_data=progress_data,
                    progress_file=progress_file,
                    model_name=model_name,
                    task_name=task_name,
                    prediction_count=res["total_examples"],
                    accuracy=acc,
                    extraction_rate=res["extraction_rate"],
                    runtime_seconds=res["runtime_seconds"],
                    dataset_fingerprint=expected_fp,
                    base_model_name=base_model_name,
                    base_model_revision=base_model_revision,
                    eval_config=eval_config,
                    status="completed",
                    total_examples=res["total_examples"],
                    last_completed_index=res["total_examples"] - 1
                )

                # Remove completed task's temporary checkpoint file
                if ckpt_file.exists():
                    try:
                        ckpt_file.unlink()
                    except OSError:
                        pass
        finally:
            # Memory cleanup between model variants
            del evaluator
            del model
            if device == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()

    # Verify all required combinations are completed before writing final reports
    missing_combos = [
        (m, t)
        for m in models
        for t in tasks
        if t not in evaluation_matrix.get(m, {}) or t not in detailed_metrics.get(m, {})
    ]
    if missing_combos:
        raise RuntimeError(
            f"Cannot generate final cross-task report: incomplete combinations {missing_combos}"
        )

    # 3. Generate Markdown Cross-Task Evaluation Table
    md_lines = [
        "# Cross-Task Evaluation Matrix",
        "",
        f"**Base Model:** `{base_model_name}`  ",
        f"**Date:** {time.strftime('%Y-%m-%d %H:%M:%S')}  ",
        f"**Precision:** `{torch_dtype}` | **Device:** `{device}`  ",
        "",
        "| Model | BOOLQ | GSM8K | ARC-EASY |",
        "|---|---|---|---|"
    ]

    model_display_names = {
        "base": "Base",
        "boolq": "BOOLQ adapter",
        "gsm8k": "GSM8K adapter",
        "arc_easy": "ARC-EASY adapter"
    }

    for m in models:
        row_name = model_display_names.get(m, m)
        b_score = evaluation_matrix[m].get("boolq", 0.0)
        g_score = evaluation_matrix[m].get("gsm8k", 0.0)
        a_score = evaluation_matrix[m].get("arc_easy", 0.0)
        md_lines.append(f"| {row_name} | {b_score*100:.2f}% | {g_score*100:.2f}% | {a_score*100:.2f}% |")

    md_content = "\n".join(md_lines) + "\n"
    md_file = out_path / "cross_task_matrix.md"
    atomic_write_text(md_file, md_content)

    # 4. Save JSON Matrix
    matrix_file = out_path / "cross_task_matrix.json"
    full_report = {
        "base_model": base_model_name,
        "evaluation_matrix": evaluation_matrix,
        "detailed_metrics": detailed_metrics,
        "task_metadata": task_metadata,
        "generation_config": {
            "do_sample": False,
            "temperature": 0.0,
            "task_max_new_tokens": TASK_MAX_NEW_TOKENS
        },
        "evaluation_timestamp": time.time()
    }
    atomic_write_json(matrix_file, full_report)

    # 5. Save Reproducibility Manifest
    manifest_file = out_path / "reproducibility_manifest.json"
    manifest = {
        "experiment_name": "cross_task_evaluation",
        "base_model": {
            "name": base_model_name,
            "revision": base_model_revision,
            "torch_dtype": torch_dtype
        },
        "models_evaluated": models,
        "tasks_evaluated": tasks,
        "generation_parameters": {
            "do_sample": False,
            "temperature": 0.0,
            "max_new_tokens": TASK_MAX_NEW_TOKENS,
            "decoding_strategy": "greedy"
        },
        "task_provenance": task_metadata,
        "evaluation_matrix": evaluation_matrix,
        "artifacts_saved": {
            "matrix_json": str(matrix_file),
            "matrix_markdown": str(md_file),
            "progress_json": str(progress_file),
            "predictions_directory": str(pred_path)
        }
    }
    atomic_write_json(manifest_file, manifest)

    print("\n" + "=" * 70)
    print("CROSS-TASK EVALUATION COMPLETE")
    print(f"Matrix JSON : {matrix_file}")
    print(f"Matrix MD   : {md_file}")
    print(f"Progress    : {progress_file}")
    print(f"Manifest    : {manifest_file}")
    print("=" * 70)
    print("\n" + md_content)

    return full_report
