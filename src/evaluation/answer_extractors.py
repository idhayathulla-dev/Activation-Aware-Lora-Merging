"""
Answer Extraction and Normalization Engine for Cross-Task Benchmark Evaluation.

Implements documented, deterministic extraction rules for:
- BoolQ: binary classification (yes / no).
- GSM8K: exact match numeric answer extraction and canonical normalization.
- ARC-Easy: standardized multiple-choice option key extraction (A / B / C / D).
"""

import re
from typing import Any, Dict, Optional, Tuple


def normalize_numeric_string(raw: str) -> str:
    """
    Normalizes numeric strings by stripping whitespace, currency symbols, commas,
    and trailing zeroes for floats that represent integers.
    """
    cleaned = raw.strip().replace(",", "").replace("$", "").replace("%", "")
    if cleaned.endswith("."):
        cleaned = cleaned[:-1]
    try:
        val = float(cleaned)
        if val.is_integer():
            return str(int(val))
        return str(val)
    except ValueError:
        return cleaned


def extract_boolq_prediction(text: str) -> Optional[str]:
    """
    Extracts binary boolean answer ('yes' or 'no') from model generated text.

    Priority:
    1. Targeted prompt phrases (e.g., 'answer is yes', 'answer: no')
    2. Leading token at beginning of generation
    3. First word boundary occurrence of yes/no/true/false
    """
    if not text or not isinstance(text, str):
        return None
    cleaned = text.strip().lower()

    # Pattern 1: Targeted answer phrase
    phrase_match = re.search(
        r"(?:the\s+answer\s+is|answer\s*[:=]|answer\s+with\s+yes\s+or\s+no\s*[:=]?)\s*(yes|no|true|false)\b",
        cleaned,
        re.IGNORECASE
    )
    if phrase_match:
        val = phrase_match.group(1).lower()
        return "yes" if val in ["yes", "true"] else "no"

    # Pattern 2: Leading token (including concatenated turn boundary like 'yesHuman:')
    lead_match = re.match(r"^(yes|no|true|false)(?:\b|(?=human\b))", cleaned, re.IGNORECASE)
    if lead_match:
        val = lead_match.group(1).lower()
        return "yes" if val in ["yes", "true"] else "no"

    # Pattern 3: First occurrence of yes or no
    tokens = re.findall(r"\b(yes|no|true|false)\b", cleaned, re.IGNORECASE)
    if tokens:
        val = tokens[0].lower()
        return "yes" if val in ["yes", "true"] else "no"

    return None


def extract_gsm8k_prediction(text: str) -> Optional[str]:
    """
    Extracts the final numeric answer from GSM8K generation using standard benchmark extraction.

    Priority:
    1. Standard GSM8K '#### <number>' annotation.
    2. Standard conclusion phrase (e.g. 'the answer is <number>', 'total is <number>').
    3. Trailing number in the generated response.
    """
    if not text or not isinstance(text, str):
        return None

    # Step 1: Standard GSM8K delimiter '####'
    if "####" in text:
        tail = text.split("####")[-1]
        nums = re.findall(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?", tail)
        if nums:
            return normalize_numeric_string(nums[0])

    # Step 2: Concluding answer phrases
    phrase_matches = re.findall(
        r"(?:the\s+(?:final\s+)?answer\s+is|final\s+answer\s*[:=]|answer\s*[:=]|total\s*(?:is|[:=]))\s*[:\$]?\s*([-+]?\d+(?:,\d{3})*(?:\.\d+)?)",
        text,
        re.IGNORECASE
    )
    if phrase_matches:
        return normalize_numeric_string(phrase_matches[-1])

    # Step 3: Fallback to the last numeric sequence in text
    all_numbers = re.findall(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?", text)
    if all_numbers:
        return normalize_numeric_string(all_numbers[-1])

    return None


def extract_arc_prediction(text: str) -> Optional[str]:
    """
    Extracts standardized multiple-choice letter ('A', 'B', 'C', 'D') from ARC-Easy generation.

    Priority:
    1. Explicit choice notation: '(A)', 'Option A', 'Choice B', 'Answer: C'
    2. Leading letter at start of generation: 'A.', 'B:', 'C)'
    3. First isolated uppercase letter A-D
    """
    if not text or not isinstance(text, str):
        return None

    label_map = {"1": "A", "2": "B", "3": "C", "4": "D"}

    # Pattern 1: Explicit choice phrases
    phrase_match = re.search(
        r"(?:(?:the\s+)?(?:correct\s+)?answer\s*(?:is)?\s*[:]?\s*|\boption\s*|\bchoice\s*|\()([A-D1-4])(?:\)|\b|\.|\:)",
        text,
        re.IGNORECASE
    )
    if phrase_match:
        lbl = phrase_match.group(1).upper()
        return label_map.get(lbl, lbl)

    # Pattern 2: Leading letter at start of response (including concatenated 'AHuman:' / 'BHuman ' turn boundaries)
    lead_match = re.match(r"^\s*([A-D1-4])(?:\b|\.|\:|\))", text, re.IGNORECASE)
    if lead_match:
        lbl = lead_match.group(1).upper()
        return label_map.get(lbl, lbl)

    human_turn_match = re.match(r"^\s*([A-D])(?=Human\b)", text)
    if human_turn_match:
        return human_turn_match.group(1).upper()

    # Pattern 3: First isolated letter A-D
    isolated_letters = re.findall(r"\b([A-D])\b", text)
    if isolated_letters:
        return isolated_letters[0].upper()

    return None


def extract_prediction(text: str, task_name: str) -> Optional[str]:
    """Unified dispatcher for task-specific prediction extraction."""
    clean_task = task_name.lower().replace("-", "_")
    if clean_task == "boolq":
        return extract_boolq_prediction(text)
    elif clean_task == "gsm8k":
        return extract_gsm8k_prediction(text)
    elif clean_task in ["arc_easy", "ai2_arc"]:
        return extract_arc_prediction(text)
    else:
        raise ValueError(f"Unsupported task for extraction: '{task_name}'")


def compute_metric(prediction: Optional[str], ground_truth: Any, task_name: str) -> bool:
    """
    Evaluates correctness of prediction against ground truth target.

    Args:
        prediction: Extracted model prediction string or None.
        ground_truth: Ground truth target (bool, string, or number).
        task_name: Task identifier ('boolq', 'gsm8k', 'arc_easy').

    Returns:
        Boolean indicating exact match / accuracy correctness.
    """
    if prediction is None:
        return False

    clean_task = task_name.lower().replace("-", "_")

    if clean_task == "boolq":
        if isinstance(ground_truth, bool):
            target_str = "yes" if ground_truth else "no"
        else:
            target_str = str(ground_truth).strip().lower()
            if target_str in ["true", "1"]:
                target_str = "yes"
            elif target_str in ["false", "0"]:
                target_str = "no"
        return prediction.lower() == target_str

    elif clean_task == "gsm8k":
        norm_gt = normalize_numeric_string(str(ground_truth))
        norm_pred = normalize_numeric_string(str(prediction))
        return norm_pred == norm_gt

    elif clean_task in ["arc_easy", "ai2_arc"]:
        label_map = {"1": "A", "2": "B", "3": "C", "4": "D"}
        raw_gt = str(ground_truth).strip().upper()
        norm_gt = label_map.get(raw_gt, raw_gt)
        return str(prediction).strip().upper() == norm_gt

    else:
        raise ValueError(f"Unsupported task for evaluation: '{task_name}'")
