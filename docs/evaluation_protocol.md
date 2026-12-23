# Frozen Evaluation Protocol (Stage G — Baseline Finalization)

This document freezes the deterministic evaluation, answer-extraction, and provenance protocol for all subsequent merging experiments (Stage H onward).

## 1. Model & Decoding Configuration

| Parameter | Value |
|---|---|
| **Base Model** | `Qwen/Qwen2.5-0.5B-Instruct` |
| **Pinned Base Revision SHA** | `7ae557604adf67be50417f59c2c2f167def9a775` |
| **Inference Precision** | `float32` on CUDA |
| **Decoding Strategy** | Greedy (`do_sample=False`, `temperature=0.0`) |
| **Max New Tokens** | BoolQ: `16`, GSM8K: `256`, ARC-Easy: `32` |

## 2. Official Evaluation Splits & Pinned Provenance

| Task | Dataset | Config | Split | Count | Pinned Commit SHA | Evaluation SHA-256 Fingerprint |
|---|---|---|---|---:|---|---|
| **BoolQ** | `google/boolq` | `null` | `validation` | 3,270 | `35b264d03638db9f4ce671b711558bf7ff0f80d5` | `b814b6b952bf050a1cacdaf039b89316f3758ca5fd9f86b6d533d26b2afaa106` |
| **GSM8K** | `openai/gsm8k` | `main` | `test` | 1,319 | `740312add88f781978c0658806c59bc2815b9866` | `cc606eb92fba021c244fa7c269b5f876bb0b1b235324031e745ae95947facab0` |
| **ARC-Easy** | `allenai/ai2_arc` | `ARC-Easy` | `test` | 2,376 | `210d026faf9955653af8916fad021475a3f00453` | `33ffc4961089d5c8a68e850992388016582b1b1dee54eaa7a7e161ec13f0700c` |

## 3. Frozen Deterministic Answer Extraction Rules (`stage_g_1.0`)

Implemented in `src/evaluation/answer_extractors.py`:

- **BoolQ (`extract_boolq_prediction`, metric: accuracy):**
  1. Targeted answer phrases (`answer is yes/no/true/false`, `answer: yes/no`).
  2. Leading token at start of generation, including concatenated turn boundaries (`yesHuman:`, `noHuman:`).
  3. First word-boundary occurrence of `yes`/`no`/`true`/`false`.
  4. Otherwise `None` (marked unextracted and incorrect; never guessed).
- **GSM8K (`extract_gsm8k_prediction`, metric: normalized exact match):**
  1. Standard `#### <number>` delimiter.
  2. Concluding answer phrases (`the answer is <number>`, `total is <number>`).
  3. Trailing numeric sequence.
  4. Normalization strips commas, currency symbols (`$`, `%`), and `.0` integer suffixes.
- **ARC-Easy (`extract_arc_prediction`, metric: accuracy):**
  1. Explicit choice notation (`(A)`, `Option A`, `Choice B`, `Answer: C`), mapping `1-4` $\to$ `A-D`.
  2. Leading choice letter at start of response (`A.`, `B:`, `C)`), plus conservative concatenated turn-boundary rule `^\s*([A-D])(?=Human\b)` (handles `AHuman:`, `BHuman:`, etc. without matching English words such as `AHumanities`).
  3. First isolated uppercase letter `A-D`.
  4. Otherwise `None` (e.g., `'E'`, rambling prose without choice letter; never guessed).
