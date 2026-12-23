# Stage H: Calibration Activation Collection & Statistical Protocol

## 1. Mathematical Formulation

In Activation-Distribution-Aware LoRA Merging (`src/merging/activation_aware_knots.py`), the regularized activation-weighted parameter reconstruction objective is:

$$\| (\Delta W - \widehat{\Delta W}) C_\lambda^{1/2} \|_F^2 = \operatorname{Tr}(E C_\lambda E^\top) = \frac{1}{K} \sum_{k=1}^K \frac{1}{N_k} \sum_{n=1}^{N_k} \| E x_{n,k} \|_2^2 + \lambda \| E \|_F^2$$

where $x_{n,k} \in \mathbb{R}^{d_{\text{in}}}$ is the exact input activation vector entering target linear layer $W_0 + \Delta W$.

### Centered Covariance vs. Uncentered Second Moment
- **Uncentered Second Moment ($M_2$):**
  $$M_{2,k} = \frac{1}{N_k} \sum_{n=1}^{N_k} x_{n,k} x_{n,k}^\top = \frac{1}{N_k} X_k^\top X_k$$
  This is the exact matrix required by `activation_aware_knots_merge` because $E$ multiplies $x_{n,k}$ without mean subtraction.
- **Activation Mean ($\mu_k$) and Centered Covariance ($\Sigma_k$):**
  $$\mu_k = \frac{1}{N_k} \sum_{n=1}^{N_k} x_{n,k}, \qquad \Sigma_k = M_{2,k} - \mu_k \mu_k^\top$$
  Both are computed and stored separately alongside activation energy $\operatorname{Tr}(M_{2,k})$ and centered trace $\operatorname{Tr}(\Sigma_k)$.

### Task-Balanced Aggregation ($1/K$ Equal Weighting)
To prevent tasks with longer prompts or more valid tokens from dominating the geometry:
$$M_{2,\text{balanced}} = \frac{1}{K} \sum_{k=1}^K M_{2,k}, \qquad \mu_{\text{balanced}} = \frac{1}{K} \sum_{k=1}^K \mu_k$$
$$\Sigma_{\text{balanced,mixture}} = M_{2,\text{balanced}} - \mu_{\text{balanced}} \mu_{\text{balanced}}^\top, \qquad \Sigma_{\text{balanced,mean}} = \frac{1}{K} \sum_{k=1}^K \Sigma_k$$

## 2. Numerical Precision & Token Selection Policy

- **Accumulator Precision:** `torch.float64` on CPU (`sum_x`, `sum_xxT`, symmetrized via `0.5 * (M + M.T)`).
- **Token Selection Policy:** Prompt tokens only (`preprocess_dataset(..., is_training=False, max_seq_length=512)`). Padding tokens (`attention_mask == 0`) are strictly excluded. No generated tokens, evaluation examples, or ground-truth answer labels are used.
- **Hook Registration:** Forward pre-hooks attached once per canonical outer target module (`q_proj`, `v_proj`; 48 modules on `Qwen2.5-0.5B-Instruct`), compatible with plain `nn.Linear`, `StandaloneLoRALinear`, and `peft.tuners.lora.Linear`.

## 3. Colab CUDA Execution Command

```bash
python scripts/collect_activations.py \
  --adapters-dir /content/drive/MyDrive/activation_aware_lora_merging_artifacts/adapters \
  --output-dir /content/drive/MyDrive/activation_aware_lora_merging_artifacts/calibration \
  --device cuda \
  --torch-dtype float32 \
  --batch-size 4 \
  --max-seq-length 512 \
  --mode final \
  --resume
```
