# Guaranteeing `k = 1` in Every Optimizer Step for Looped Pretraining

## Why

Looped transformers reuse the same middle stack of layers `k` times per token. During Elastic-Loop Recurrent (ELR) pretraining, we sample `k` randomly from `{1, 2, ..., k_max}` so one model learns to work well at both shallow (`k = 1`) and deep (`k = 4, 5, 6, 8`) depths.

There is a catch: when `k` is sampled purely at random, some optimizer steps contain **no `k = 1` examples at all**. Over many steps, the model's weights drift toward deeper loops, and its single-pass (`k = 1`) accuracy drops. Setting a small override fraction like `0.1` only fixes this if gradient accumulation is large (`grad_accum_steps >= 10`); with `grad_accum_steps = 2`, `2 × 0.1 = 0.2`, so the override fires only once every 5 steps.

## What

Helion now sets `mixed_depth_k1_override_fraction` across **29 mixed-depth pretrain configs** (all 16 new `helion_700m/` and `helion_8b/` looped configs plus 13 existing mixed-depth configs) so that **`k = 1` is anchored into every optimizer step whenever `grad_accum_steps >= 2`**, while leaving the dedicated fixed/phase configs (`helion_700m_looped/k4.yaml`, `helion_8b_looped/k1.yaml`, and `helion_8b_looped/k4.yaml`) untouched.

We also added [mixture_of_recursions](https://github.com/raymin0223/mixture_of_recursions.git) as a git submodule at `third_party/mixture_of_recursions` for future reference and comparison.

**No new GPU loss or throughput benchmark is claimed here** — this post documents the exact scheduling rule, config audit, and limits.

---

## 1. How the Rotating `k = 1` Override Works

Imagine an optimizer step made of `N = grad_accum_steps` microbatches. The override quota is:

```text
quota = grad_accum_steps × mixed_depth_k1_override_fraction
```

- When **`quota >= 1.0`**, at least **one microbatch in every optimizer step** is forced to `k = 1`.
- On each step, the forced `k = 1` slot rotates across microbatch indices so no fixed data slot is always shallow.
- `n_override` is capped at `num_micro - 1`, so when `sampled_k > 1`, at least one microbatch still runs the deeper loop.

```mermaid
flowchart LR
    subgraph S1["Step 1 (sampled k = 4)"]
      M1A["microbatch 0: k = 1"]
      M1B["microbatch 1: k = 4"]
    end
    subgraph S2["Step 2 (sampled k = 4)"]
      M2A["microbatch 0: k = 4"]
      M2B["microbatch 1: k = 1"]
    end
    S1 -->|"gradients combined"| OPT1["Optimizer Step 1\n(has k=1 + k=4)"]
    S2 -->|"gradients combined"| OPT2["Optimizer Step 2\n(has k=4 + k=1)"]
```

*Caption: With `batch_size = 2`, `grad_accum_steps = 2`, and `mixed_depth_k1_override_fraction = 0.5`, `quota = 1.0`. Every optimizer step combines gradients from one `k = 1` microbatch and one deeper-loop microbatch, rotating which slot gets `k = 1`.*

## 2. Worked Example: `batch_size = 2, grad_accum_steps = 2`

Each optimizer step processes `2 × 2 = 4` sequences split across 2 microbatches (`micro_idx = 0` and `1`):

| Setting | `quota` | Step 1 (`k=4`) | Step 2 (`k=4`) | Every step has `k = 1`? |
| --- | :---: | :---: | :---: | :---: |
| `frac = 0.0` (old default) | `0.00` | `[4, 4]` | `[4, 4]` | No |
| `frac = 0.1` | `0.20` | `[4, 4]` | `[4, 4]` (fires every 5th step) | No |
| **`frac = 0.5`** | **`1.00`** | **`[1, 4]`** | **`[4, 1]`** | **Yes (2 of 4 samples)** |

The rule generalizes directly to larger accumulation counts:

| `grad_accum_steps` | `mixed_depth_k1_override_fraction` | `quota` | `k = 1` microbatches / step |
| :---: | :---: | :---: | :---: |
| `2` | `0.50` | `1.00` | `1` (every step) |
| `4` | `0.25` | `1.00` | `1` (every step) |
| `16` | `0.10` | `1.60` | `1–2` (every step) |
| `1` | `0.50` | `0.50` | `1` every 2nd step (see limits) |

## 3. Configs Updated vs Left Untouched

- **Updated (`quota >= 1.0`, every step guaranteed):**
  - All 16 new `helion_700m/` and `helion_8b/` looped configs (`k=1..4, 1..5, 1..6, 1..8`, both dense and MoE 1+16): `ga = 2`, `frac = 0.5`.
  - `helion_700m_elr_looped_gqa_bf16_muon8bit.yaml`: `ga = 2`, `frac = 0.5`.
  - `helion_800m_elr_looped_bf16_muon8bit.yaml`, `helion_7b_elr_looped.yaml`: `ga = 4`, `frac = 0.25`.
  - `helion_8b_elr_looped.yaml`, `wsd_micro_anneal.yaml`: `ga = 16`, `frac = 0.1`.
  - Already compliant: `helion_8b_looped/k1_4_uniform.yaml` and `helion_8b_looped/k1_4_torchtitan_fp8.yaml` (`ga = 16`, `frac = 0.1`).
- **Updated (`ga = 1` legacy configs, `frac = 0.5`):**
  - `helion_1b_elr_looped*.yaml` (4 files), `helion_2b_elr_looped.yaml`, `helion_5b_elr_looped.yaml`, `helion_800m_elr_looped.yaml`, `helion_800m_elr_looped_alternating.yaml`.
- **Intentionally left untouched:**
  - `helion_700m_looped/k4.yaml` (fixed `k = 4` baseline).
  - `helion_8b_looped/k4.yaml` (fixed `k = 4` baseline).
  - `helion_8b_looped/k1.yaml` (phase-marker `k = 1` baseline).

## 4. Checkpoint Default & Submodule

Alongside this update:
- Default `TrainConfig.save_every_steps` was lowered from `5000` to **`2000`** across code and pretrain YAMLs.
- `https://github.com/raymin0223/mixture_of_recursions.git` was added as a submodule at `third_party/mixture_of_recursions`.

## Limits & Open Questions

1. **Single-microbatch configs (`batch_size = 1, grad_accum_steps = 1`).** With only one sequence per optimizer step, `k = 1` and `k > 1` cannot coexist in the same step. Setting `frac = 0.5` alternates `k = 1` onto roughly half the steps, and `StepRunner._warn_if_k1_override_inactive` logs a warning. Raising `grad_accum_steps` to `>= 2` enables true per-step mixing.
2. **Per-microbatch vs per-sample granularity.** `StepRunner._microbatch_loops` assigns one `k` per microbatch. When `batch_size = 2, grad_accum_steps = 2`, the override runs `k = 1` on **2 of 4 samples** (one whole microbatch) rather than splitting a single microbatch into mixed depths — avoiding extra padding or variable-depth kernel launches.
3. **Unmeasured effect on loss.** These config changes are validated for schema and schedule math, but have not yet been compared head-to-head in a long GPU run against `frac = 0.0`.
