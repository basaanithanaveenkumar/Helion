# BF16 + 8-bit AdamW: Shrinking Optimizer State 4× with Blockwise `int8`

## Why

When you train a Large Language Model (LLM) with the standard **AdamW** optimizer (Adaptive Moment Estimation with decoupled Weight decay), the model weights are only a small fraction of your GPU (Graphics Processing Unit) memory budget.

For every single parameter, AdamW stores two extra `float32` (32-bit floating point, 4 bytes) running averages:

- **First moment (`m`)**: smoothed average of recent gradients (`4 bytes/param`).
- **Second moment (`v`)**: smoothed average of squared gradients (`4 bytes/param`).

That is **8 bytes per parameter** just for optimizer state. For **Helion 800M** (`827M` parameters), standard `float32` AdamW state alone takes **6.62 GB** (`6.16 GiB`) — four times bigger than the `bfloat16` (Brain Floating Point 16-bit) model weights themselves (`1.65 GB`). On a 12 GB consumer GPU like an RTX 3060, optimizer memory quickly leaves no room for long-context activations.

## What

Helion adds **`AdamW8Bit`** (`src/helion/training/optimizers/adamw_8bit.py`), registered via **`AdamW8BitBuilder`** (`@OPTIMIZERS.register("adamw_8bit")` in `src/helion/training/optimizers/adamw_8bit_builder.py`), and a controlled ablation config at [`configs/training/pretrain/helion_800m_bf16_adamw8bit.yaml`](../../configs/training/pretrain/helion_800m_bf16_adamw8bit.yaml).

- **Symmetric blockwise `int8` quantization** (`block_size = 256`) compresses `m` and `v` from **`8 B/param`** down to **`2 B/param`** (`int8` values) plus a tiny `0.031 B/param` of `float32` per-block scales — nearly **4× smaller optimizer state**.
- **Master weights stay in `float32`** (`pure_bf16: false`, `precision: bf16`), so forward/backward matmuls use fast `bfloat16` autocast while parameter updates keep full precision.
- **No external CUDA extension required**: implemented in pure PyTorch with unit-tested `load_state_dict` preservation for `int8` buffers and `float32` scales.
- **Status**: The 4,500-step `helion_800m_bf16_adamw8bit` pretraining run has **not been executed yet**; numbers below are exact byte calculations, not measured loss/throughput benchmarks.

## A tiny worked example: 4-element blockwise quantization

Suppose one block of length 4 inside the first moment `m` holds:

```text
m_block = [ 0.04, -0.02,  0.00,  0.01 ]
```

1. **Find the block scale** (largest absolute value):
   $$\text{scale} = \max(|0.04|, |-0.02|, |0.00|, |0.01|) = 0.04$$
2. **Map the block to `int8` range `[-127, 127]`**:
   $$q = \text{round}\!\left(m \times \frac{127}{\text{scale}}\right) = \text{round}\!\left([127,\; -63.5,\; 0,\; 31.75]\right) = [127,\; -64,\; 0,\; 32]$$
3. **Store** `q` as 4 `int8` bytes (instead of 16 `float32` bytes) and `scale = 0.04` as a single `float32`.
4. **Dequantize** on the next optimizer step:
   $$\hat{m} = q \times \frac{0.04}{127} = [0.04000,\; -0.02016,\; 0.00000,\; 0.01008]$$

The reconstruction error is tiny (`<= 0.00016` here), and because each block of `256` elements gets its own `scale`, one giant outlier in layer A cannot squash small gradients in layer B to zero.

## How Helion does it

```mermaid
flowchart LR
    G["Gradient g (bf16/fp32)"] --> F["Cast to fp32"]
    MQ["State: m_q (int8) + m_scale (fp32)"] --> DM["Dequantize m"]
    VQ["State: v_q (int8) + v_scale (fp32)"] --> DV["Dequantize v"]
    F --> UPD["EMA update in fp32:<br/>m = b1*m + (1-b1)*g<br/>v = b2*v + (1-b2)*g^2"]
    DM --> UPD
    DV --> UPD
    UPD --> QM["Quantize m -> m_q, m_scale"]
    UPD --> QV["Quantize v -> v_q, v_scale"]
    UPD --> STEP["Bias-corrected step<br/>applied to fp32 master weight"]
```

In [`AdamW8Bit._step_param`](../../src/helion/training/optimizers/adamw_8bit.py), every step follows the same sequence:

1. Cast the incoming gradient to `float32`.
2. Dequantize `m_q`/`m_scale` and `v_q`/`v_scale` back to `float32` with `_dequantize_blockwise`.
3. Update both Exponential Moving Averages (EMAs) in `float32`.
4. Re-quantize `m` and `v` back to symmetric `int8` (`[-127, 127]`) with `_quantize_blockwise(block_size=256)`.
5. Apply decoupled weight decay (`1 - lr * weight_decay`) and the bias-corrected AdamW step to the parameter.

`AdamW8BitBuilder` splits parameters into two groups: tensors with `ndim >= 2` receive `weight_decay: 0.1`, while 1D tensors (biases and normalization scales) get `weight_decay: 0.0`.

## Key config (`helion_800m_bf16_adamw8bit.yaml`)

```yaml
training:
  precision: bf16
  pure_bf16: false
  use_fp8: false
  optimizer:
    type: adamw_8bit
    lr: 0.0003
    betas: [0.9, 0.95]
    eps: 1.0e-8
    weight_decay: 0.1
    block_size: 256
    use_kahan: false
  max_steps: 4500
  seq_len: 4096
  use_gradient_checkpointing: true
```

## Memory breakdown for `helion_800m` (`827M` parameters)

Values below use decimal gigabytes (`1 GB = 10^9 bytes`) for model weights, gradients, and optimizer states (excluding activations and KV cache):

| Component | Standard `fp32` AdamW | `bf16` + `AdamW8Bit` | Difference |
| --- | ---: | ---: | ---: |
| Master weights (`fp32`, 4 B/p) | 3.31 GB | 3.31 GB | 0.00 GB |
| Gradients (`fp32`, 4 B/p) | 3.31 GB | 3.31 GB | 0.00 GB |
| First moment `m` | 3.31 GB (`fp32`) | 0.83 GB (`int8`) | −2.48 GB |
| Second moment `v` | 3.31 GB (`fp32`) | 0.83 GB (`int8`) | −2.48 GB |
| Block scales (`block_size=256`, `fp32`) | — | 0.026 GB | +0.026 GB |
| **Static total (no activations)** | **13.23 GB** | **8.30 GB** | **−4.93 GB (−37%)** |

*(If gradients are stored in `bf16` instead of `fp32`, the static total drops another `1.65 GB`, to `6.64 GB`.)*

## Honest limits

- **No executed training curve yet:** The 4,500-step `helion_800m_bf16_adamw8bit` ablation has not been run yet, so we do not claim parity in final validation loss or perplexity.
- **Compute overhead in pure PyTorch:** Because `_quantize_blockwise` and `_dequantize_blockwise` run as PyTorch ops rather than fused Triton/CUDA kernels, step time is slower than fused `bitsandbytes` kernels (see [`bf16_muon_8bit.md`](bf16_muon_8bit.md) for the local `bitsandbytes` integration notes).
- **Per-block scale memory is tiny, not zero:** At `block_size=256`, `m_scale` and `v_scale` add ~`25.8 MB` for `827M` parameters — negligible compared to the `4.96 GB` saved.
- **Rounding noise on `v`:** Symmetric `int8` uses half its range for negative values even though the second moment `v >= 0`. This keeps the implementation simple and uniform, though unsigned `uint8` or dynamic exponent quantization can capture slightly more precision for `v`.
