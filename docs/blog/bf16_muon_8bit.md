# BF16 + 8-bit Muon: Quantized Momentum + 8-bit Auxiliary AdamW

## Why

**Muon** (MomentUm Orthogonalized by Newton-Schulz) often converges faster than AdamW on 2D hidden-layer weight matrices, and it already saves state compared to AdamW: instead of storing two moment buffers (`m` and `v`), Muon stores only **one** momentum buffer (`m`) for 2D+ matrix weights.

Still, on a large model, keeping that momentum buffer in full precision adds up, and Muon still needs an auxiliary **AdamW** optimizer for non-matrix parameters (embeddings, normalization layers, biases, and output heads). Putting **both** Muon's momentum buffer and the auxiliary AdamW states into **8-bit blockwise `int8`** cuts optimizer memory even further.

## What

Helion's planned 8-bit Muon setup pairs **`Muon8Bit`** with [`configs/training/pretrain/helion_800m_bf16_muon8bit.yaml`](../../configs/training/pretrain/helion_800m_bf16_muon8bit.yaml), directly inspired by [`bitsandbytes` issue #1973](https://github.com/bitsandbytes-foundation/bitsandbytes/issues/1973) (`theblackcat102/bitsandbytes`, `feature/muon` branch, **MIT license**).

- **Local permissive vendor packages**: this branch brings in **`ext_pkgs/bitsandbytes`** and **`thirdparty/grokfast`** (both **MIT**-licensed, commercial-friendly).
- **Upstream reference numbers from `bitsandbytes` issue #1973** (NOT Helion runs):
  - Model: **`Qwen3-4B-Base`** in `bf16`, **50 training steps**.
  - Allocated memory: **`13.63 GB`** (8-bit Muon) vs **`23.73 GB`** (baseline), a **`−43%`** reduction.
  - Peak memory: **`−26%`**.
- **Design**: 8-bit quantized momentum buffer + **Newton-Schulz** orthogonalization for 2D+ hidden weight matrices, and **8-bit AdamW** (`m_q`, `v_q` in `int8`) for embeddings, norms, biases, and heads.
- **Status**: No Helion `helion_800m_bf16_muon8bit` pretraining benchmark has been executed yet.

## A tiny worked example: what Newton-Schulz orthogonalization does

Suppose a gradient matrix $G$ is nearly rank-1 — one direction is huge and another is tiny:

$$
G = \begin{bmatrix} 10 & 0 \\ 0 & 0.1 \end{bmatrix}
$$

A standard SGD/momentum step pushes weights almost exclusively along the first direction (`10`) and barely moves the second (`0.1`).

**Newton-Schulz orthogonalization** normalizes $G$ so its largest singular value is $\le 1$, then applies a short **quintic polynomial** update (5 iterations in Helion's [`Muon`](../../src/helion/training/optimizers/muon.py)):

$$
X_{k+1} = a X_k + (b\, X_k X_k^\top + c\, (X_k X_k^\top)^2)\, X_k, \qquad (a, b, c) = (3.4445,\; -4.7750,\; 2.0315)
$$

That iteration pulls all singular values toward **`1`**, turning $G$ into an approximately orthogonal matrix close to:

$$
\text{ortho}(G) \approx \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}
$$

Every informative direction gets a balanced step size without needing a per-parameter second moment `v` buffer.

## How Helion splits parameters in `Muon8Bit`

```mermaid
flowchart TD
    P["Model parameters"] --> Split{"2D+ hidden weight matrix?<br/>(not embed / lm_head / norm / bias)"}
    Split -->|Yes: use_muon=True| DeqM["Dequantize momentum buffer m_q (int8)<br/>using fp32 block scale"]
    DeqM --> Mom["Nesterov momentum update"]
    Mom --> QM["Re-quantize m -> m_q (int8)"]
    Mom --> NS["5-step quintic Newton-Schulz<br/>(in bfloat16)"]
    NS --> StepM["Decoupled weight decay +<br/>orthogonalized step"]
    Split -->|No: embed / head / norm / bias| A8["8-bit Auxiliary AdamW<br/>(m_q, v_q in int8 + fp32 scales)"]
    A8 --> StepA["Bias-corrected AdamW step"]
```

Why keep `embed`, `lm_head`, norms, and biases on 8-bit AdamW instead of Muon?
- **1D tensors** (norms, biases) are not matrices, so orthogonalization does not apply.
- **Embeddings and `lm_head`** have very sparse, frequency-skewed token gradients where AdamW's per-coordinate adaptive scaling handles rare tokens better than matrix orthogonalization.

## State bytes per parameter (comparison)

| Optimizer | 2D+ hidden matrices | Auxiliary params (`embed`, `lm_head`, norms) |
| --- | ---: | ---: |
| Standard `fp32` AdamW | `8 B/param` (`m, v` in `fp32`) | `8 B/param` (`m, v` in `fp32`) |
| `AdamW8Bit` (`block_size=256`) | `2.03 B/param` (`m_q, v_q` in `int8` + scales) | `2.03 B/param` (`m_q, v_q` in `int8` + scales) |
| Standard `Muon` (`fp32` mom + `fp32` AdamW) | `4 B/param` (`m` in `fp32`) | `8 B/param` (`m, v` in `fp32`) |
| **`Muon8Bit` (`int8` mom + `AdamW8Bit`)** | **`1.02 B/param`** (`m_q` in `int8` + scale) | **`2.03 B/param`** (`m_q, v_q` in `int8` + scales) |

*(Per-block `fp32` scale overhead at `block_size=256` is `4 B / 256 ≈ 0.016 B/param` per quantized buffer.)*

## Local third-party packages on this branch

- **`ext_pkgs/bitsandbytes`** (`MIT` license): local checkout used as the reference for 8-bit quantized optimizer kernels and the `feature/muon` work discussed in issue #1973.
- **`thirdparty/grokfast`** (`MIT` license): local checkout of the Grokfast gradient-filtering utility, kept separate from core Helion training code.

## Honest limits

- **Upstream numbers are not Helion numbers:** The `13.63 GB` vs `23.73 GB` allocated (`−43%`) and `−26%` peak figures come directly from **`bitsandbytes` issue #1973** on **`Qwen3-4B-Base`** (`bf16`, 50 steps). Helion has **not** measured `helion_800m_bf16_muon8bit` yet.
- **No quality parity claim yet:** 8-bit momentum quantization plus 5-step `bfloat16` Newton-Schulz iterations can interact with MoE routing and long-horizon pretraining stability; controlled 4,500-step ablations against `AdamW8Bit` and `Muon` are still pending.
- **Config & class rollout:** `helion_800m_bf16_muon8bit.yaml` and `Muon8Bit` are tracked on `feat/muon8bit-ext-pkgs-and-blogs` and require verification tests before full pretraining runs.
