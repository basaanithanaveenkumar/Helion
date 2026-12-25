# Pure BF16 Low-Memory Training: Kahan Summation + 8-bit AdamW

## Why

Keeping an `fp32` (32-bit floating point) master copy of every weight costs **4 bytes per parameter** — `3.31 GB` for **Helion 800M** (`827M` parameters). If you drop the `fp32` master copy and train weights directly in **`bfloat16`** (Brain Floating Point 16-bit, **2 bytes per parameter**), you immediately save `1.65 GB`.

There is a catch: `bfloat16` only has **7 mantissa bits** (about 2–3 decimal digits of precision). When your learning rate produces a small update like `-0.001` and adds it to a weight like `1.0`, **`bfloat16` rounds the update completely away**: `1.0 + 0.001 == 1.0`. After thousands of steps, learning stalls.

## What

Helion adds optional **Kahan summation** directly inside **`AdamW8Bit`** (`use_kahan: true` in [`src/helion/training/optimizers/adamw_8bit.py`](../../src/helion/training/optimizers/adamw_8bit.py)), paired with [`configs/training/pretrain/helion_800m_pure_bf16_kahan_8bit.yaml`](../../configs/training/pretrain/helion_800m_pure_bf16_kahan_8bit.yaml).

- **Compensation buffer (`comp`)**: stores the rounding error left over from each `bfloat16` weight update in the same dtype as the parameter (`2 B/param`), so tiny updates accumulate until they are large enough to flip the weight.
- **Combined with `int8` moments (`m_q`, `v_q`)**: total static state for `helion_800m` (`827M` params) is **`6.64 GB`** (`bf16` weights + `bf16` grads + `bf16` `comp` + `int8` `m, v` + `fp32` scales) — roughly **half** of standard `fp32` master + `fp32` AdamW (`13.23 GB`).
- **Safe checkpoint reload**: `AdamW8Bit.load_state_dict` explicitly restores `m_scale` and `v_scale` in `float32` because PyTorch's default `Optimizer.load_state_dict` casts floating-point state tensors down to `param.dtype` (`bfloat16`).
- **Status**: Unit-tested logic, **not yet run** for the full 4,500-step `helion_800m` pretraining ablation.

## A tiny worked example: why `1.0 + 0.001 == 1.0` in BF16

Near `1.0`, `bfloat16` values are spaced by $2^{-7} = 1/128 = 0.0078125$. The halfway point to the next representable number (`1.0078125`) is **`0.00390625`**.

### Without Kahan summation

| Step | Expression | Exact value | Rounded to `bf16` |
| ---: | --- | ---: | ---: |
| 1 | `1.0 + 0.001` | `1.001` | **`1.0`** (lost!) |
| 2 | `1.0 + 0.001` | `1.001` | **`1.0`** (lost!) |
| 3 | `1.0 + 0.001` | `1.001` | **`1.0`** (lost!) |
| 4 | `1.0 + 0.001` | `1.001` | **`1.0`** (lost!) |

All four updates vanish.

### With Kahan summation (`comp` residual buffer)

| Step | `target = w + comp + delta` | Rounded `w` (`bf16`) | Saved `comp = target - w` |
| ---: | ---: | ---: | ---: |
| 1 | `1.0 + 0.000 + 0.001 = 1.001` | `1.0000000` | `+0.001` |
| 2 | `1.0 + 0.001 + 0.001 = 1.002` | `1.0000000` | `+0.002` |
| 3 | `1.0 + 0.002 + 0.001 = 1.003` | `1.0000000` | `+0.003` |
| 4 | `1.0 + 0.003 + 0.001 = 1.004` | **`1.0078125`** | **`-0.0038125`** |

On step 4, the accumulated residual crosses `0.00390625`, the weight actually moves, and the slight overshoot (`-0.0038125`) is carried forward so the long-term average stays unbiased.

## How Helion does it

```mermaid
flowchart TD
    P["param (bf16)"] --> F["base = param.float()<br/>apply weight decay"]
    C["comp residual (bf16)"] --> ADD["target = base + comp.float() + delta"]
    F --> ADD
    D["delta (fp32)<br/>from 8-bit AdamW"] --> ADD
    ADD --> RND["rounded = target.to(bf16)"]
    RND --> OUTP["param.copy_(rounded)"]
    ADD --> ERR["err = target - rounded.float()"]
    RND --> ERR
    ERR --> OUTC["comp.copy_(err.to(bf16))"]
```

In [`AdamW8Bit._apply_update`](../../src/helion/training/optimizers/adamw_8bit.py):

```python
if use_kahan:
    comp = state["comp"]
    base = param.float()
    if weight_decay > 0.0:
        base = base * (1.0 - lr * weight_decay)
    target = base + comp.float() + delta
    rounded = target.to(param.dtype)
    comp.copy_((target - rounded.float()).to(comp.dtype))
    param.copy_(rounded)
    return
```

And in **`AdamW8Bit.load_state_dict`**, there is a subtle PyTorch gotcha: by default, `torch.optim.Optimizer.load_state_dict()` casts every floating-point tensor inside `state` to match `param.dtype`. In pure `bfloat16` mode, that would silently truncate `m_scale` and `v_scale` from `float32` down to `bfloat16` on resume! Helion clones the raw `m_scale` and `v_scale` tensors before calling `super().load_state_dict(state_dict)` and restores them as `torch.float32` afterward (while also enforcing `torch.int8` for `m_q` and `v_q`).

## Key config (`helion_800m_pure_bf16_kahan_8bit.yaml`)

```yaml
training:
  precision: bf16
  pure_bf16: true
  use_fp8: false
  optimizer:
    type: adamw_8bit
    lr: 0.0003
    betas: [0.9, 0.95]
    eps: 1.0e-8
    weight_decay: 0.1
    block_size: 256
    use_kahan: true
  max_steps: 4500
  seq_len: 4096
  use_gradient_checkpointing: true
```

## Honest tradeoff: Kahan `bf16` vs `fp32` master weights

| Memory item (`helion_800m`, `827M` params) | `fp32` master + `bf16` grad + `AdamW8Bit` | Pure `bf16` + Kahan + `AdamW8Bit` |
| --- | ---: | ---: |
| Weights | 3.31 GB (`fp32`) | 1.65 GB (`bf16`) |
| Gradients | 1.65 GB (`bf16`) | 1.65 GB (`bf16`) |
| Kahan `comp` buffer | — | 1.65 GB (`bf16`) |
| 8-bit `m_q, v_q` + `fp32` scales | 1.68 GB | 1.68 GB |
| **Static total** | **6.64 GB** | **6.64 GB** |

Look closely at that table — **it is an honest tradeoff**:

- **Same static byte count as `fp32` master + `bf16` grad** (`4 + 2 = 2 + 2 + 2` bytes per param)! Kahan summation only beats `fp32` master weights on **memory** when you would otherwise have kept `fp32` **gradients** too (`8.30 GB` vs `6.64 GB`), or when you share the `bf16` forward weight buffer directly without keeping a second `bf16` cast copy during autocast.
- **No extra `fp32 -> bf16` weight cast on every forward pass**: because `param` is already `bfloat16`, pure `bf16` avoids allocating transient `bf16` weight copies during forward/backward.
- **Higher precision floor for tiny residuals**: `comp` stores its *own* exponent separately from `param`, so very small residuals can retain relative precision even when `|comp| << |param|`.
- **Not yet benchmarked end-to-end**: The 4,500-step `helion_800m` comparison between `pure_bf16: false` and `pure_bf16: true` + Kahan has not been executed yet.
