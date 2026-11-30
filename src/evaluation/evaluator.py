"""
Cross-Task Evaluation Engine for Activation-Distribution-Aware LoRA Merging.

Evaluates base model and all task-specific LoRA adapters across all benchmark tasks.
Produces reproducible per-example prediction logs, aggregate accuracy metrics,
cross-task evaluation matrices (JSON and Markdown), and provenance manifests.
"""

import gc
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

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
        batch_size: int = 1
    ) -> Dict[str, Any]:
        """
        Evaluates the model on a task evaluation split.
        Returns aggregate metrics and per-example prediction records.
        """
        eval_subset = examples[:max_samples] if max_samples is not None else examples
        max_new_tokens = TASK_MAX_NEW_TOKENS.get(task_name.lower(), 32)

        predictions_log: List[Dict[str, Any]] = []
        correct_count = 0
        extracted_count = 0
        start_time = time.time()

        for idx, ex in enumerate(eval_subset):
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
    limit: Optional[int] = None
) -> Dict[str, Any]:
    """
    Executes cross-task evaluation of every model variant across every benchmark task.
    Saves predictions, evaluation matrix JSON, Markdown summary table, and reproducibility manifest.
    """
    out_path = Path(output_dir)
    pred_path = out_path / "predictions"
    pred_path.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print(" CROSS-TASK BENCHMARK EVALUATION PIPELINE ")
    print("=" * 70)
    print(f"Models to Evaluate : {models}")
    print(f"Tasks to Evaluate  : {tasks}")
    print(f"Hardware Device    : {device}")
    print(f"Torch Precision    : {torch_dtype}")
    print(f"Sample Limit       : {limit if limit is not None else 'Full evaluation split'}")
    print(f"Execution Mode     : {mode}")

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

    # 2. Iterate through each model variant
    evaluation_matrix: Dict[str, Dict[str, float]] = {m: {} for m in models}
    detailed_metrics: Dict[str, Dict[str, Any]] = {m: {} for m in models}

    for model_name in models:
        print("\n" + "-" * 70)
        print(f"EVALUATING MODEL VARIANT: {model_name.upper()}")
        print("-" * 70)

        # Load fresh model instance
        model, tokenizer, model_meta = load_evaluation_model(
            model_variant=model_name,
            base_model_name=base_model_name,
            adapters_dir=adapters_dir,
            device=device,
            torch_dtype=torch_dtype,
            prefer_mock=prefer_mock
        )
        evaluator = ModelEvaluator(model=model, tokenizer=tokenizer, device=device)

        for task_name in tasks:
            task_examples = eval_datasets[task_name]
            print(f"  --> Running on [{task_name.upper()}] ({min(len(task_examples), limit or len(task_examples))} examples)...")

            res = evaluator.evaluate_task(
                task_name=task_name,
                examples=task_examples,
                max_samples=limit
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

            # Save per-example prediction artifacts
            pred_file = pred_path / f"{model_name}_{task_name}_predictions.json"
            with open(pred_file, "w", encoding="utf-8") as pf:
                json.dump({
                    "model_variant": model_name,
                    "task_name": task_name,
                    "model_metadata": model_meta,
                    "metrics": {
                        "accuracy": acc,
                        "total": res["total_examples"],
                        "correct": res["correct_examples"],
                        "extraction_rate": res["extraction_rate"]
                    },
                    "predictions": res["predictions"]
                }, pf, indent=2)

        # Memory cleanup between model variants
        del evaluator
        del model
        if device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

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
    with open(md_file, "w", encoding="utf-8") as f:
        f.write(md_content)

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
    with open(matrix_file, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)

    # 5. Save Reproducibility Manifest
    manifest_file = out_path / "reproducibility_manifest.json"
    manifest = {
        "experiment_name": "cross_task_evaluation",
        "base_model": {
            "name": base_model_name,
            "revision": "main",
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
            "predictions_directory": str(pred_path)
        }
    }
    with open(manifest_file, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("\n" + "=" * 70)
    print("CROSS-TASK EVALUATION COMPLETE")
    print(f"Matrix JSON : {matrix_file}")
    print(f"Matrix MD   : {md_file}")
    print(f"Manifest    : {manifest_file}")
    print("=" * 70)
    print("\n" + md_content)

    return full_report
