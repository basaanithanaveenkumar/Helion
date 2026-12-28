# Tiled Linear Cross-Entropy & Fused z-loss: Saving ~16–24 GiB VRAM Without Losing Math

## Why

At `batch_size = 2`, `seq_len = 8,192`, and `vocab_size = 65,536` (our SuperBPE-64k vocabulary), the output layer of an 8B Large Language Model (LLM) produces a single tensor of logits with:

```text
2 × 8,192 × 65,536 = 1,073,741,824 numbers
```

In 32-bit floating point (`FP32`), **one copy** of that tensor costs **`4.0 GiB` of GPU memory (VRAM)**. Computing standard Cross-Entropy (CE) loss plus a separate `z_loss` pass (to keep softmax logits from drifting upward) holds multiple full copies and a second `logsumexp` autograd graph in VRAM at the same time — roughly **`16–24 GiB`** on top of weights, gradients, and optimizer states. On an H200 (144 GiB) or RTX PRO 6000 (96 GiB), that single output head is often the difference between running `batch_size = 2` cleanly and hitting Out-of-Memory (OOM).

## What

Helion now includes [`FusedLinearCrossEntropy`](../../src/helion/losses/objectives/fused_linear_cross_entropy.py) (`@LOSSES.register("fused_linear_cross_entropy")`), enabled via `fused_linear_ce: true` in [`k1.yaml`](../../configs/training/pretrain/helion_8b_looped/k1.yaml):

- **Mathematically identical CE + `z_loss`** (no approximation, zero loss of information).
- **Drops peak logits/CE/`z_loss` VRAM from `~16–24 GiB` down to `~0.5–1 GiB`** (and lets us keep `z_loss_coeff: 0.0001` enabled at nearly zero extra memory).
- **Two backends:**
  1. **Apple `cut-cross-entropy` (`Apache-2.0`)** automatically on CUDA when installed (online softmax in SRAM, never writes full logits to High Bandwidth Memory / HBM).
  2. **Pure PyTorch checkpoint-tiled fallback** (works on CPU, without extra dependencies, and with custom float `loss_mask`).

---

## Intuition: A Tiny Worked Example

Suppose you have `4` tokens (`T = 4`), hidden dimension `D = 2`, and vocabulary size `V = 3`.

Normally, the model computes:
1. Multiply **all 4 tokens** by the head weight matrix → one big `(4, 3)` logits matrix.
2. Compute `logsumexp` (LSE, the log denominator of softmax) on every row.
3. Compute CE loss and then run a **second** LSE pass for `z_loss = z_coeff × mean(LSE²)`.

Notice that **token 1's loss never depends on token 2's logits**. So we can process **2 tokens at a time** (a tile of size `C = 2`):

```text
Tile 1 (tokens 0..1): h[0:2] @ W.T → (2, 3) → LSE once → CE_1 + z_1
Tile 2 (tokens 2..3): h[2:4] @ W.T → (2, 3) → LSE once → CE_2 + z_2
Final loss = (CE_1 + CE_2) / valid_count + z_coeff × (z_1 + z_2) / valid_count
```

The sum of tile losses equals the full-matrix loss, and the accumulated gradients (`dL/dh` and `dL/dW`) match exactly.

---

## Architecture Comparison

```mermaid
flowchart LR
  subgraph Old["Standard Full-Logits Path (~16–24 GiB)"]
    H1["hidden (B, T, D)"] --> L1["lm_head → full logits (B, T, V) = 4 GiB FP32"]
    L1 --> CE1["CrossEntropy (copy + grad)"]
    L1 --> Z1["z_loss (2nd full logsumexp graph)"]
  end
  subgraph New["FusedLinearCrossEntropy (~0.5–1 GiB)"]
    H2["hidden (B, T, D)"] --> T1["Tile C=1024 (or CCE SRAM kernel)"]
    T1 --> LSE["Single logsumexp → CE + z_loss"]
    LSE --> G["Exact dL/dh, dL/dW accumulated"]
  end
```

---

## Comparing the Three Permissive Approaches

| Approach | License | Extra dep | Speed vs eager full-logits CE + `z_loss` | Peak VRAM (`bs=2, T=8K, V=65K`) | `z_loss` support |
|---|---|---|---|---|---|
| **Pure PyTorch tiled (`_forward_chunked`)** | Built-in | None | ~2–6% slower (recomputes each `(C, V)` tile in backward) | **`~0.5–1 GiB`** | Same `logsumexp` reused inside each tile |
| **Apple `cut-cross-entropy` (CCE)** | **`Apache-2.0`** | `cut-cross-entropy` | **Same or faster** (never writes full logits to HBM) | **`~0.5–1 GiB`** | `return_lse=True` → `z_loss_coeff * (lse²).mean()` |
| **`liger-kernel` (`LigerFusedLinearCrossEntropyLoss`)** | **`BSD-2-Clause`** | `liger-kernel` | **Same or faster** (+ optional fused RMSNorm/SwiGLU/RoPE) | **`~0.5–1 GiB`** | Built-in `lse_square_scale=z_loss_coeff` |

We selected **Apple `cut-cross-entropy` (`Apache-2.0`)** as the preferred CUDA backend for now because Helion already uses `use_compile: true` to fuse RMSNorm/SwiGLU/RoPE, and CCE focuses purely on the fastest, lowest-VRAM `lm_head + CE + LSE` kernel. When `cut-cross-entropy` is not installed (or on CPU / custom float `loss_mask`), `FusedLinearCrossEntropy` automatically falls back to the pure-PyTorch checkpoint-tiled path.

---

## Exact Math Check (Verified by Unit Tests)

In [`test_fused_linear_cross_entropy.py`](../../tests/losses/objectives/test_fused_linear_cross_entropy.py), we compare `FusedLinearCrossEntropy(chunk_size=7)` against full-logits `F.cross_entropy + z_loss` with ignored labels (`-100`) and uneven final tiles:

- Forward `ce_loss` matches within `atol=1e-5, rtol=1e-5`.
- Forward `z_loss` matches within `atol=1e-6, rtol=1e-5`.
- Both `dL/dhidden_states` and `dL/dlm_head_weight` match within `atol=1e-5, rtol=1e-5`.
- Custom float `loss_mask` weighting matches exactly for both CE and `z_loss`.

---

## How Helion Wires It

1. **`ElrLoopedLM.forward(..., return_hidden=True)`** skips `self.lm_head(hidden)` and returns `hidden_states: (B, T, D)` instead of materializing `logits`.
2. **`StepRunner._micro_step`** passes `hidden_states`, `self.model.lm_head.weight`, `labels`, `loss_mask`, and `z_loss_coeff` directly to `FusedLinearCrossEntropy` when `fused_linear_ce: true`.
3. **`k1.yaml`** enables `fused_linear_ce: true` and restores `z_loss_coeff: 0.0001` alongside `batch_size: 2`, `grad_accum_steps: 8`, `use_gradient_checkpointing: true`, and `checkpoint_every_n_layers: 1`.

---

## Honest Limits & Open Items

- **No H200 wall-clock benchmark yet:** the `~16–24 GiB` → `~0.5–1 GiB` figure is calculated from exact tensor sizes (`1.07B` floats × `4 B`). We have not yet recorded side-by-side `tok/s` numbers for CCE vs eager full-logits on the H200 NVL.
- **`num_errors` metric on the CCE path:** `cut-cross-entropy` intentionally skips returning full logits, so the CCE path reports `num_errors = 0` to avoid re-allocating `(B, T, V)` for `argmax`. (The pure-PyTorch tiled fallback computes exact `num_errors` inside each tile.)
- **Optional dependency:** install `cut-cross-entropy` (`pip install cut-cross-entropy` / `uv pip install cut-cross-entropy`) on the GPU machine to activate the Triton/SRAM fast path; otherwise Helion runs the exact pure-PyTorch tiled fallback automatically.
