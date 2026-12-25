# Fitting 8K-Context `helion_1b` Pretraining on a 12 GB RTX 3060

## Why
Training a Large Language Model (LLM) with an **8,192-token context window** on a consumer GPU (NVIDIA GeForce RTX 3060, `11.63 GiB` usable VRAM, Video Random Access Memory) hits memory walls long before compute becomes the bottleneck.

When we tried to run just **1 training step** of `configs/training/pretrain/nano.yaml` (`helion_1b`, `1.17B` parameters, `seq_len=8192`, `vocab_size=65,536`, `bf16`), PyTorch immediately crashed with `CUDA out of memory` trying to allocate a single **4.00 GiB** tensor. We needed to find where every gigabyte went and cut unnecessary allocations without changing the model math.

## What
We eliminated the two biggest transient VRAM spikes on CUDA while keeping CPU unit tests and numerical math identical:

1. **Wired the fast CUDA attention path** (`FlashAttention-4` / `FlashAttention-2` / PyTorch `SDPA`, Scaled Dot-Product Attention) into `GroupedQueryAttention`, `SlidingWindowAttention` (using a compact `bool` window mask on SDPA when `T > window_size`), and `MultiHeadLatentAttention`.
2. **Chunked `CrossEntropyLoss`** in `float32` (`chunk_size=1024` tokens) so the loss never materializes a full `(B * T, V)` `fp32` logit copy.
3. **Allowed empty optional `weights` placeholders** in `PortValidator` so fused kernels don't violate Section 9 port contracts.

**Measured VRAM drop per step attempt (`B=1, T=8192, V=65,536`, RTX 3060):**
- **Before (eager attention + unchunked CE):** OOM trying to allocate **`4.00 GiB`**
- **After fast SDPA/FA2 path (unchunked CE):** OOM trying to allocate **`2.00 GiB`**
- **After chunked `CrossEntropyLoss` (`chunk_size=1024`):** OOM trying to allocate **`256.00 MiB`** (**`8×` smaller CE spike**, missed by only **`74 MiB`** while another benchmark process held **`2.26 GiB`**)

On our standalone RTX 3060 `bf16` micro-benchmark (`B=1, H=16, D=64, T=8192`), PyTorch SDPA (bundled FA2 kernel) ran in **`5.73 ms / 2,177 MB`** vs eager attention's **`85.64 ms / 6,256 MB`** (**`14.95×` faster, `2.87×` less VRAM**).

---

## Where the Gigabytes Go (From Scratch)
Think of GPU memory during one training step as five buckets stacked on top of each other:

```mermaid
flowchart TD
    A["1. Model Weights (1.17B params)"] --> B["2. Attention Scores (B x H x T x T)"]
    B --> C["3. Saved Layer Activations"]
    C --> D["4. Cross-Entropy Logits (B x T x V)"]
    D --> E["5. Gradients + Optimizer States"]
```

A quick worked example with numbers from `helion_1b` (`B=1, H=16, T=8192, V=65,536`):

- **Eager attention matrix:** `1 × 16 × 8192 × 8192 × 4 bytes (fp32 softmax)` = **`4.00 GiB`** *just for one layer's scores/weights*.
- **Compact `bool` sliding-window mask (SDPA):** `1 × 1 × 8192 × 8192 × 1 byte` = **`64 MiB`** (**`64×` smaller** than a `4.00 GiB` float `-inf` mask).
- **LM head `bf16` logits:** `1 × 8192 × 65536 × 2 bytes` = **`1.00 GiB`**.
- **Unchunked `fp32` cross-entropy cast:** `1 × 8192 × 65536 × 4 bytes` = **`2.00 GiB`**.
- **Chunked `fp32` cross-entropy (`chunk_size=1024`):** `1024 × 65536 × 4 bytes` = **`256 MiB`** (**`8×` smaller**, exact same `fp32` per-token loss).

---

## The Three Fixes We Made

### 1. Fast CUDA Attention Path (`SDPA` / `FA2` / `FA4`)
Previously, `GroupedQueryAttention`, `SlidingWindowAttention`, and `MultiHeadLatentAttention` always ran eager `Q @ K^T` so they could return the full `(B, H, T, T)` `weights` tensor for diagnostics.

Now, when running on **CUDA** with no external mask (and no logit soft-cap for GQA), they call `self.fa_dispatch.forward(...)`:
- Uses **FA4** (Hopper/Blackwell), **FA2** (Ampere, when `flash_attn` is installed), or **PyTorch SDPA** (bundled FlashAttention-2 kernel on SM86).
- On `SlidingWindowAttention` with SDPA and `seq_len > window_size`, passes a compact `torch.bool` keep-mask (`64 MiB` at `T=8192`) instead of materializing a float additive mask.
- Keeps the eager path on **CPU** and whenever an external mask is passed, so all existing unit tests asserting exact attention weights stay green.

### 2. Optional Empty `weights` Port in `PortValidator`
Fused attention kernels do not return the `(B, H, T, T)` matrix, so our first CUDA run failed cleanly at the contract boundary:

```text
ShapeMismatchError: helion_1b.prelude.swa_1024.0.self_attn_1, port 'weights':
expected shape ['B', 'H', 'T', 'T'] ... got [0].
```

We marked `weights` as `optional=True` on all three attention layers, skipped the shape check in `PortValidator._check_mapped_value` only when `spec.optional and val.numel() == 0`, and ignored empty `weights` in `GraphDiagnostics.record`. Required ports remain strictly validated.

### 3. Chunked `float32` Cross-Entropy Loss
In `CrossEntropyLoss.forward`, calling `logits.float().reshape(-1, V)` allocates a `2.00 GiB` buffer at `T=8192, V=65,536`. Slicing `flat_logits` into chunks of `1,024` tokens computes the exact same `float32` softmax per token in **`256 MiB`**.

---

## Measured Progression (`nano.yaml --max-steps 1`)

| Attempt | Change Applied | Result | Failing Allocation | PyTorch Allocated | Other Process on GPU |
| :--- | :--- | :--- | ---: | ---: | ---: |
| 1 | Baseline (eager attention, unchunked CE) | `OOM` | **`4.00 GiB`** | `6.81 GiB` | `906 MiB` |
| 2 | Fast CUDA SDPA/FA2 path (before port fix) | `ShapeMismatchError` | — | — | — |
| 3 | Optional empty `weights` port | `OOM` | **`2.00 GiB`** | `7.82 GiB` | `2.26 GiB` |
| 4 | Chunked `CrossEntropyLoss` (`chunk_size=1024`) | `OOM` (**74 MiB short**) | **`256.00 MiB`** | `8.56 GiB` | `2.26 GiB` |

Verification on CPU:
- `ruff check` on all modified modules: **All checks passed**
- `pytest -q tests/nn/layers/attention tests/core/nodes/test_graph_diagnostics.py`: **73 passed**
- `pytest -q tests/core/nodes/ tests/training/`: **75 passed**
- `pytest -q tests/losses/`: **28 passed**

---

## What Activation Checkpointing Does Here
`configs/training/pretrain/nano.yaml` already sets:

```yaml
use_gradient_checkpointing: true
checkpoint_every_n_layers: 1
```

Instead of storing every layer's internal activations during the forward pass, PyTorch saves only the layer's **input tensor** and recomputes that layer's forward pass during backward (`use_reentrant=False`). Setting `checkpoint_every_n_layers: 1` checkpoints every layer (`idx % 1 == 0`) for minimum VRAM at the cost of roughly one extra forward pass per layer during backward.

---

## Honest Limits & What Is Still Open
- **Step 1 has not completed end-to-end yet.** Attempt 4 ran while our background 500-step benchmark process (PID `296685`) held **`2.26 GiB`** of VRAM, leaving `182.25 MiB` free for a `256.00 MiB` allocation.
- **`fp32` master weights + optimizer states exceed 12 GB for 1.17B params:**
  Even on an empty RTX 3060 (`11.63 GiB`), `fp32` master weights (`4.36 GiB`) + `fp32` gradients (`4.36 GiB`) + Muon/AdamW optimizer states (`~4.5+ GiB` allocated during `optimizer.step()`) add up to **`~13+ GiB`**. Once PID `296685` exits, we will re-run step 1 and measure the exact ceiling. Fitting `helion_1b` cleanly with optimizer states on 12 GB will likely require **pure `bf16` weights/states** (`~2.34 GiB` weights + `~2.34 GiB` grads + `~2.34 GiB` optimizer states ≈ `7–9 GiB`) or a smaller proxy config.
- **Uninstalled `flash_attn` wheel:** `flash_attn` (FA2) is not installed locally, so `FlashAttentionDispatch` logs the fallback and uses **PyTorch SDPA** (which still dispatches its bundled FlashAttention-2 kernel on SM86 Ampere).
