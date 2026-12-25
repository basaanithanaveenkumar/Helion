# FP8 Standard Training with Transformer Engine Delayed Scaling

## Why

Moving matrix multiplications from `bfloat16` (16-bit Brain Floating Point) down to **FP8** (8-bit Floating Point) cuts tensor bandwidth in half and lets NVIDIA **Hopper** (`H100`, `SM90`), **Ada** (`L40S`, `SM89`), and **Blackwell** (`B200`, `SM100`) Tensor Cores execute matmuls at up to twice the peak FLOP/s (floating-point operations per second).

The catch is tiny dynamic range: FP8 values saturate or underflow easily if you just cast tensors naively. **NVIDIA Transformer Engine (TE)** solves this with **delayed scaling** — tracking a sliding history of recent maximum absolute values (`amax`) and using that history to pick a safe scaling factor for the *next* step.

## What

Helion adds **`Fp8Context`** in [`src/helion/training/engine/fp8_context.py`](../../src/helion/training/engine/fp8_context.py) and a pretraining config at [`configs/training/pretrain/helion_800m_fp8.yaml`](../../configs/training/pretrain/helion_800m_fp8.yaml).

- Supports three validated TE recipes: **`delayed_scaling`** (`DelayedScaling`), **`block_scaling`** (`Float8BlockScaling`), and **`current_scaling`** (`Float8CurrentScaling`).
- **Fail-fast hardware guard**: `Fp8Context` checks CUDA availability, GPU compute capability **`>= (8, 9)` (`SM89+`)**, and whether `transformer-engine` is installed. On an **RTX 3060 (`SM86`)**, it raises an explicit **`RuntimeError`** — **no silent fallback** to `bf16`.
- **Documents required layer exclusions**: embeddings (`embed`), output projection (`lm_head`), normalization layers (`rms_norm` / `final_norm`), and Mixture-of-Experts (`MoE`) routers must stay out of FP8.
- **Status**: `Fp8Context` has not been run on `SM89+` hardware in this repo yet, and per-module TE exclusions are currently **documented as a note**, not yet wired inside `Fp8Context`.

## A tiny worked example: why scaling matters in FP8

FP8 comes in two common formats:
- **`E4M3`** (4 exponent bits, 3 mantissa bits): more precision, smaller range (max value `448`).
- **`E5M2`** (5 exponent bits, 2 mantissa bits): wider range (max value `57344`), coarser precision.

Suppose a linear layer produces activations with max absolute value `amax = 0.01`.
If you cast directly to `E4M3`, small values collapse toward zero. With **scaling**:

1. Pick a scale factor so the largest value sits safely inside `E4M3`'s sweet spot (say around `224`):
   $$\text{scale} = \frac{224}{0.01} = 22400$$
2. Multiply `x * scale` before casting to FP8, run the fast FP8 matmul, then multiply the output by `1 / scale` in higher precision.
3. In **delayed scaling**, TE reuses the `amax` history from *previous* iterations to choose `scale`, avoiding an extra full-tensor synchronization pass right before every matmul.

## How Helion does it

```mermaid
flowchart TD
    Enter["with Fp8Context(enabled=True, recipe='delayed_scaling'):"] --> En{"enabled?"}
    En -->|No| Noop["nullcontext() (no-op)"]
    En -->|Yes| Cuda{"torch.cuda.is_available()?"}
    Cuda -->|No| Err1["Raise RuntimeError"]
    Cuda -->|Yes| Cap{"Compute capability >= (8, 9)?<br/>(Ada / Hopper / Blackwell)"}
    Cap -->|No e.g. RTX 3060 SM86| Err2["Raise RuntimeError<br/>(no silent fallback)"]
    Cap -->|Yes| Pkg{"transformer_engine installed?"}
    Pkg -->|No| Err3["Raise RuntimeError"]
    Pkg -->|Yes| Rec["Build TE recipe:<br/>DelayedScaling / Float8BlockScaling /<br/>Float8CurrentScaling"]
    Rec --> Auto["te.fp8_autocast(enabled=True, fp8_recipe=...)"]
```

### Hardware check in `Fp8Context`

When `use_fp8: true` is set on an Ampere GPU like an RTX 3060 (`SM86`), Helion refuses to pretend it ran FP8:

```text
RuntimeError: FP8 training (use_fp8=True) requires Hopper/Ada/Blackwell (SM89+),
but detected CUDA compute capability 8.6 (SM86).
Install transformer-engine on an SM89+ GPU or set use_fp8: false.
```

That guarantees any FP8 run you launch actually uses hardware FP8 Tensor Cores instead of silently training in `bf16` under a misleading config name.

## Key config (`helion_800m_fp8.yaml`)

```yaml
# Note: Requires Hopper/Blackwell (SM89+) + transformer-engine; RTX 3060 (SM86) raises RuntimeError.
# Exclude embed, lm_head, norms, and MoE routers from FP8 casting in TE recipes.
training:
  precision: bf16
  pure_bf16: false
  use_fp8: true
  fp8_recipe: delayed_scaling
  optimizer:
    type: adamw
    lr: 0.0003
    weight_decay: 0.1
  max_steps: 4500
  seq_len: 4096
  use_gradient_checkpointing: true
```

## Which layers should be excluded from FP8?

Not every tensor tolerates 8-bit arithmetic. As noted in `helion_800m_fp8.yaml`, standard FP8 training keeps these layers in `bf16`/`fp32`:

| Layer | Why exclude from FP8? |
| --- | --- |
| **`embed`** (token embeddings) | Discrete lookup table, not a compute-bound matmul; quantization hurts rare tokens. |
| **`lm_head`** (output logits) | Small relative errors in logits shift softmax probabilities and cross-entropy loss. |
| **Norms** (`rms_norm`, `final_norm`, `qk_norm`) | Sensitive variance/reciprocal-sqrt math; cheap in memory/FLOPs anyway. |
| **MoE routers** | Tiny linear gates decide *which* experts fire; rounding errors can flip routing decisions. |

## Honest limits

- **Per-module exclusions are not yet wired in `Fp8Context`:** Right now `Fp8Context` wraps the forward pass with `te.fp8_autocast(enabled=True, fp8_recipe=...)` and documents the `embed`, `lm_head`, norm, and MoE router exclusions as a note in `helion_800m_fp8.yaml`. Explicit per-module `te.Linear` replacement and exclusion masks are still future work.
- **Not yet executed on `SM89+` hardware:** This development machine uses an RTX 3060 (`SM86`), so only the config validation and fail-fast `RuntimeError` paths have been exercised locally. No FP8 throughput or loss numbers are claimed here.
- **Requires optional `transformer-engine`:** It is not a hard dependency for base Helion installs.
