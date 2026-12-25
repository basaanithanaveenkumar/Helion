# Reference Loss Weighting and Valid-Token Averaging in Helion

## Why

When you pretrain a modern Large Language Model (LLM) with Mixture-of-Experts (MoE) and Multi-Token Prediction (MTP), you are usually optimizing more than one loss term at the same time. Two silent bugs ruin runs like this:

1. **Unanchored auxiliary weights:** If auxiliary terms (like MoE load balancing or logit penalties) are tuned without anchoring them to next-token Cross-Entropy (CE), they can drown out the actual language-modeling objective.
2. **Unequal-token batch reweighting:** If micro-batches have different numbers of valid (unmasked, non-padding) target tokens, averaging each micro-batch loss by `1 / grad_accum_steps` silently gives short micro-batches the same gradient weight as full micro-batches.

## What

Helion anchors all pretraining loss configs to the reference formula:

$$
\mathcal{L} = 1.0 \times \mathcal{L}_{\text{CE}} + \sum_i \lambda_i \times \mathcal{L}_{\text{aux}, i}
$$

and updates [`StepRunner`](../../src/helion/training/engine/step_runner.py) so gradient-accumulated steps weight micro-batches by their **valid target token share** rather than a flat `1 / grad_accum_steps`.

### Reference starting-point weights (now in YAML configs)

| Term | Example weight ($\lambda_i$) | Source reference | Config key |
|---|---:|---|---|
| Next-token cross-entropy | `1.0` | Reference objective | `total.weights.next_token` |
| Multi-Token Prediction (MTP) | `0.3` | DeepSeek-V3 | `total.weights.mtp` |
| Logit Z-loss | `0.0001` (`1e-4`) | PaLM | `total.weights.z_loss` / `z_loss_coeff` |
| Router z-loss | `0.001` | ST-MoE | `total.weights.router`, `total.weights.core_router` |
| MoE load balancing | `0.01` | Switch Transformer | `total.weights.moe_balance` / `moe_aux_coeff` |

These values come from specific published models and are **starting points** to ablate on Helion's own data and scale, not universal constants.

### Updated config files

- [`configs/losses/pretrain.yaml`](../../configs/losses/pretrain.yaml): `next_token: 1.0`, `mtp: 0.3`, `router: 0.001`, `core_router: 0.001`, `moe_balance: 0.01`, `z_loss: 0.0001`.
- [`configs/losses/example.yaml`](../../configs/losses/example.yaml): `next_token: 1.0`, `mtp: 0.3`, `moe_balance: 0.01`.
- Pretraining configs under `configs/training/pretrain/`:
  - MoE runs (`config.yaml`, `helion_800m.yaml`, `pi_co_moe.yaml`, `pi_co_moe_looped.yaml`): `moe_aux_coeff: 0.01`, `z_loss_coeff: 0.0001`.
  - Dense runs (`pi_co.yaml`, `pi_co_looped.yaml`): `moe_aux_coeff: 0.0`, `z_loss_coeff: 0.0001`.
- `TrainConfig` Python defaults (`z_loss_coeff=0.0`, `moe_aux_coeff=0.001`) are kept unchanged so unit tests checking opt-in defaults continue to pass.

## A tiny worked example: why unequal token counts matter

Suppose one optimizer step accumulates **2 micro-batches**:

- Micro-batch 1 has **14 valid tokens**, each with loss `2.0` → sum = `28.0`, mean = `2.0`.
- Micro-batch 2 has **10 valid tokens**, each with loss `5.0` → sum = `50.0`, mean = `5.0`.

What is the **true** average loss per valid token across the step?

$$
\text{True mean} = \frac{28.0 + 50.0}{14 + 10} = \frac{78.0}{24} = 3.25
$$

What does naive `mean(loss_1, loss_2) / 2` compute?

$$
\text{Naive mean} = \frac{2.0 + 5.0}{2} = 3.50
$$

It overweights the shorter micro-batch (10 tokens) and biases every gradient update by `+0.25` in this toy example.

```mermaid
flowchart LR
    B1["Micro-batch 1\n14 valid tokens"] --> C["Sum valid counts\nT_total = 14 + 10 = 24"]
    B2["Micro-batch 2\n10 valid tokens"] --> C
    C --> W1["weight_1 = 14 / 24"]
    C --> W2["weight_2 = 10 / 24"]
    W1 --> Back["backward(loss_1 * weight_1\n+ loss_2 * weight_2)"]
    W2 --> Back
```

In [`StepRunner.run_step`](../../src/helion/training/engine/step_runner.py), we now count valid target tokens (`(labels != -100) * loss_mask`) for each micro-batch before calling `_micro_step`, compute `weight_i = valid_i / total_valid`, and scale `total_loss * weight_i` before `.backward()`.

- When all micro-batches have equal valid token counts (such as dense packed pretraining with no padding), `valid_i / total_valid == 1 / grad_accum_steps` exactly.
- When micro-batches have unequal token counts (such as padded batches or Supervised Fine-Tuning (SFT) loss masking), the accumulated loss and parameter gradients match a **single combined full batch**, verified by `test_step_runner_weights_grad_accum_by_valid_tokens` in [`tests/training/engine/test_step_runner.py`](../../tests/training/engine/test_step_runner.py).

## Honest limits

- **Single-GPU today:** `StepRunner` now handles gradient accumulation over unequal token counts exactly. Multi-GPU Distributed Data Parallel (DDP) training is not yet active in `StepRunner`; when multi-GPU is enabled, ranks must also all-reduce both summed loss and total valid token count (rather than averaging per-rank means blindly).
- **Auxiliary terms share the micro-batch weight:** Because `total_loss = L_CE + aux` is scaled by `valid_i / total_valid`, auxiliary losses are weighted proportionally to each micro-batch's valid token count as well.
- **No new GPU ablation yet:** Enabling `z_loss_coeff: 0.0001` and raising `moe_aux_coeff` from `0.001` to `0.01` matches the published starting points above, but Helion has not yet run a side-by-side loss-curve comparison on the RTX 3060.
