# 4,000-Step Optimizer & Precision Ablation on `helion_800m` (12 GB RTX 3060)

## Why

Training an 827M-parameter Mixture-of-Experts (MoE) language model on a single 12 GB RTX 3060 (`11.63 GiB` usable VRAM) leaves almost no room for optimizer state. Standard `fp32` AdamW stores two `fp32` buffers per parameter (`m` and `v`), costing **8 bytes per parameter** — over `6.6 GB` before weights, gradients, or activations are even allocated.

We wanted to measure, side by side on the exact same model, seed, and 4K dataset cache, which **low-memory optimizer and precision recipe** gives the best validation loss, lowest peak VRAM, and highest throughput without diverging.

## What

We ran 4 controlled `4,000`-step runs of `helion_800m` (`827,038,976` unique params, `seq_len=4096`, `batch_size=1`, FlashAttention-2 on `SM86`, `z_loss_coeff=0.0`, `moe_aux_coeff=0.001`) inside Docker (`helion-cuda:cu124`).

All three 8-bit runs completed all `4,000` steps with **`non_finite_count = 0`**:

- **Best validation loss & BPB:** **`pure_bf16_kahan_8bit`** — `val/loss = 7.0658`, `val/bpb = 1.2460`, **2,067.3 tok/s** (`9,250.7 MB` peak)
- **Lowest peak VRAM & lowest train loss:** **`bf16_muon8bit`** — **`8,490.4 MB`** peak, `train/loss_ce = 3.1872`, `val/next_token_error_rate = 0.7935`, `grad_norm = 1.94` (`val/loss = 7.3759` — stronger overfitting on repeated data)
- **Baseline 8-bit mixed precision:** **`bf16_adamw8bit`** — `val/loss = 7.0833`, `val/bpb = 1.2491`, `10,215.9 MB` peak, `1,832.7 tok/s`
- **Out of memory:** **`bf16_grokfast`** (`grokfast_adamw`) — **OOM at step 0** (`> 11.63 GiB`)

---

## Which Optimizers Were Used (From Scratch)

Every optimizer updates model weights using gradients, but they differ in **what extra state they store** and **how many bits they use per number**:

```mermaid
flowchart LR
    G["Gradient g"] --> A["adamw_8bit (BF16 AMP)<br/>FP32 master + 8-bit m & uint8 v"]
    G --> B["adamw_8bit (Pure BF16 + Kahan)<br/>BF16 weights + Kahan comp + 8-bit m, v"]
    G --> C["muon_8bit (BF16 AMP)<br/>8-bit Nesterov momentum + NS-5<br/>+ 8-bit aux AdamW"]
    G --> D["grokfast_adamw (BF16 AMP)<br/>Full FP32 m, v + EMA grad buffer<br/>(OOM on 12 GB)"]
```

*What to notice:* 8-bit quantization shrinks optimizer momentum and variance buffers roughly **4×** (`2 B/param` vs `8 B/param`), which is what lets an `827M` model fit comfortably inside `11.63 GiB`.

1. **`adamw_8bit` (BF16 autocast, `use_kahan: false`)** — `lr=3e-4`, `block_size=256`. Keeps `fp32` master weights and quantizes first moment `m` (signed `int8`) and second moment `v` (non-negative `sqrt`-compressed `uint8` so a single outlier $g^2$ cannot zero out a whole 256-element block).
2. **`adamw_8bit` (Pure BF16 + Kahan summation, `use_kahan: true`)** — Drops the `fp32` master-weight copy to save VRAM and keeps a small Kahan compensation residual buffer so tiny weight updates are not lost to `bfloat16` rounding (e.g., `1.0 + 0.001 == 1.0` in `bf16`).
3. **`muon_8bit` (BF16 autocast, `use_kahan: false`)** — `lr=0.02`, `momentum=0.95`, `nesterov=true`, `ns_steps=5`, `weight_decay=0.01`, `adamw_lr=3e-4`, `block_size=256`. Applies 5 Newton-Schulz orthogonalization steps to 2D matrix updates using 8-bit momentum, while using 8-bit auxiliary AdamW for embeddings, norms, biases, and 1D parameters.
4. **`grokfast_adamw` (BF16 autocast)** — `lr=3e-4`, `grokfast_alpha=0.98`, `grokfast_lamb=2.0`. Wraps standard full-precision `fp32` AdamW with an exponential moving average (EMA) gradient filter. Storing full `fp32` `m`, `v`, and `grokfast_ema` buffers exceeded `11.63 GiB` on the RTX 3060.

---

## Measured Results (`step = 4,000`)

All values are read directly from `outputs/runs/ablation_4000_v2/*.log`:

| Config | Optimizer | Status | `train/loss_ce` | `val/loss` | `val/bpb` | `val/err_rate` | `peak_mem` (MB) | `tok/s` | `grad_norm` |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `helion_800m_pure_bf16_kahan_8bit` | `adamw_8bit` (Kahan) | **OK** | 4.2810 | **7.0658** | **1.2460** | 0.8173 | 9,250.7 | **2,067.3** | 3.78 |
| `helion_800m_bf16_adamw8bit` | `adamw_8bit` | **OK** | 4.2614 | 7.0833 | 1.2491 | 0.8192 | 10,215.9 | 1,832.7 | 9.02 |
| `helion_800m_bf16_muon8bit` | `muon_8bit` | **OK** | **3.1872** | 7.3759 | 1.3007 | **0.7935** | **8,490.4** | 1,928.4 | **1.94** |
| `helion_800m_bf16_grokfast` | `grokfast_adamw` | **OOM** | — | — | — | — | > 11,909 | — | — |

### Domain Validation Losses (`step = 4,000`)

| Config | `val/domain_loss/english` | `val/domain_loss/code` | `val/domain_loss/math` | `val/perplexity` |
| :--- | ---: | ---: | ---: | ---: |
| `pure_bf16_kahan_8bit` | 7.3886 | **6.8769** | **6.7129** | **1,171.26** |
| `bf16_adamw8bit` | **7.3813** | 6.9387 | 6.7166 | 1,191.94 |
| `bf16_muon8bit` | 7.6949 | 7.2502 | 6.9433 | 1,596.94 |

---

## Honest Limits & Open Items

1. **Data repetition / overfitting:** All 4 runs trained on the static `pretrain_train_4k` cache (`4,396,538` unique tokens), meaning `4,000` steps of `4K` tokens is **`~3.7×` passes over the same data**. That explains why `bf16_muon8bit` pushed `train/loss_ce` down to `3.1872` while its `val/loss` rose to `7.3759` (memorization). Re-running with the full rolling-cache dataset mix is required before crowning a winner for long pretraining.
2. **`bf16_grokfast` did not run on 12 GB:** To benchmark `grokfast_adamw` fairly, either run it on a larger GPU (L4 24 GB / A100 40–80 GB) or add an 8-bit EMA buffer variant.
3. **Previous divergence root cause:** Earlier runs diverged due to `z_loss_coeff > 0` combined with signed `int8` quantization of $v$ (where one outlier $g^2$ zeroed out an entire 256-element block). Switching to `z_loss_coeff: 0.0`, `moe_aux_coeff: 0.001`, and `sqrt`-compressed `uint8` `v` completely resolved divergence (`non_finite_count = 0` across all 3 completed runs).
