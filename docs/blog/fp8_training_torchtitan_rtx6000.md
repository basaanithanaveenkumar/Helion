# FP8 Training in Helion: TorchTitan Dynamic Scaling, RTX PRO 6000 & Stability Diagnostics

## Why

In a 7-billion-parameter language model running at 8,192-token sequences, **more than 90% of training compute** is spent inside large matrix multiplications (general matrix multiplies, or GEMMs): `qkv_projection`, `output_projection`, `output_gate`, `gate_up`, and `down`. On NVIDIA Hopper and Blackwell GPUs (SM90, SM100, SM120), 8-bit floating-point (FP8) Tensor Cores deliver roughly **2× the raw matrix-multiply throughput** of 16-bit brain floating-point (BF16).

The catch is **stability**: if you blindly push every layer into FP8 — especially token embeddings, the language-model output head, normalization layers, Elastic-Loop Recurrent (ELR) conditioning gates, and Mixture-of-Experts (MoE) routers — small gradients vanish or spike and training diverges.

## What

Helion uses a **TorchTitan-style dynamic FP8 recipe** via `torchao` (`Float8LinearConfig`) built specifically for single-GPU **RTX PRO 6000 Blackwell (96 GB, SM120)** runs of **Helion 7B Dense Looped (`k = 1..8`, 56L Option C, `6,785,048,064` params)** and **Helion 7B Dense Non-Looped (`6.437B` params)**:

- **Selective FP8 conversion:** Only the **`266` large fused token-mixing `nn.Linear` GEMMs** (`6.034B` params — matching Muon's parameter group 1-to-1) use dynamic **`rowwise`** FP8 scaling (`mxfp8` also selectable on SM120).
- **512 sensitive `nn.Linear` layers stay in high precision:** `embed`, `lm_head`, `norm`, `loop_conditioner`, `entry_modulation`, `adaptive_delta`, `elr_modulator`, `attn_cond`, `ffn_cond`, and `router` are automatically skipped.
- **FP32 master weights + `muon_8bit`:** Keeps static VRAM at **`~61.8 GB`** with **`~34.2 GB` activation headroom** on a 96 GB RTX PRO 6000 (vs `~84.4 GB` static / only `~11.6 GB` headroom with full FP32 `muon`).
- **Safe compile order:** `torchao` FP8 conversion runs *first*, then `torch.compile` compiles every attention and SwiGLU leaf in place. Compiling whole `prelude` / `core.block` / `coda` stages hit `torch._dynamo` `recompile_limit (8)` because gradient checkpointing breaks the graph at every layer; leaf compile needs only one recompile (SWA-1024 vs SWA-2048) on a checkpointed `k = 1, 2, 4` CPU run instead of 8.
- **Zero-overhead `Fp8Diagnostics`:** Audits every converted/skipped module at startup and monitors weights, gradients, `elr_max_abs_w`, `grad_to_weight_ratio`, `zero_grad_frac`, and peak VRAM for the first **`20` steps**, then disables itself completely.
- **One-command launchers:** `./scripts/fp8_7B_looped.sh` and `./scripts/fp8_7B_non_looped.sh` auto-install `torchao`, `flash-attn-4` (CUDA 12/13 aware), and `cut-cross-entropy` using `export UV_NO_SYNC=1` + `--no-sync`.

---

## Tiny Worked Example: Dynamic Rowwise FP8 (E4M3)

In **E4M3** (1 sign bit, 4 exponent bits, 3 mantissa bits), the largest finite representable number is **`448.0`**. If a row of activations is `[1.2, -3.5, 0.4, 2.0]`:

1. **Find row absmax:** `max(|x|) = 3.5`.
2. **Compute row scale:** `scale = 448.0 / 3.5 = 128.0`.
3. **Scale & cast to FP8:** `[153.6, -448.0, 51.2, 256.0]` → rounded to nearest E4M3 values (zero clipping, zero delayed-history staleness!).
4. **Run FP8 Tensor Core GEMM** and multiply back by `1 / (scale_x * scale_w)` in `float32`.

Because **every row** gets its own fresh scale at runtime, one outlier token in a batch of 16,384 tokens cannot crush the precision of the other 16,383 tokens.

---

## Pipeline Order & 96 GB VRAM Budget

```mermaid
flowchart LR
    A["1. Build 56L Option C model (fused QKV + gate_up)"] --> B["2. torchao dynamic FP8 (rowwise) on 266 GEMMs"]
    B --> C["3. Leaf compile: attention + SwiGLU modules"]
    C --> D["4. Fp8Diagnostics audit + steps 1..20 checks"]
    D --> E["5. StepRunner: k=1 (1..20k) -> [1] + [2,4,6,8]"]
```

*Caption: Strict initialization order guarantees FP8 scaling kernels are fused inside TorchInductor graphs, compiled leaves are reused across all `k = 1..8` loops, and `Fp8Diagnostics` catches any silent conversion bug before step 21.*

| Component (`6.785B` Dense Looped) | Dynamic FP8 + `muon_8bit` | Dynamic FP8 + full FP32 `muon` |
| --- | :---: | :---: |
| FP32 master weights (`pure_bf16: false`) | `27.14 GB` | `27.14 GB` |
| FP32 gradients | `27.14 GB` | `27.14 GB` |
| Optimizer state (`6.034B` Muon + `0.751B` AdamW) | **`~7.55 GB`** | **`~30.14 GB`** |
| **Static total (before activations)** | **`~61.8 GB`** | **`~84.4 GB`** |
| **Activation headroom on 96 GB RTX PRO 6000** | **`~34.2 GB`** (fits `bs=2, ckpt=4`) | **`~11.6 GB`** (OOM risk at `k=8`) |

*(Dynamic FP8 speeds up compute; it does **not** shrink FP32 master weights or gradients. That is why `muon_8bit` stays default on the 96 GB FP8 configs.)*

---

## Stability Checks Built Into `Fp8Diagnostics`

At startup, `[FP8 Audit]` prints:
- GPU name and SM capability (e.g., `SM120`), active recipe (`rowwise`), `regional_compile`, `debug_steps`.
- Exact counts of `converted` (`Float8Linear`) vs `kept` (`nn.Linear`) modules and parameter dtype histogram.
- **`ERROR`** if `0` `Float8Linear` modules exist or if any sensitive module matching `skip_module_patterns` was accidentally converted.

During steps `start_step + 1 .. start_step + debug_steps`, `[FP8 Debug step=X/Y]` logs to console, `<output_dir>/train.log`, and TensorBoard (`fp8_debug/*`):
- `fp8_max_abs_w` (warns if `> 200.0`, well before E4M3's `448` ceiling) and `fp8_max_abs_g`.
- `fp8_zero_grad_frac` (warns if any FP8 layer gets zero/missing grad after step 1).
- `elr_max_abs_w` and `elr_max_abs_g` for skipped ELR conditioning/gate modules.
- `grad_to_weight_ratio` (skipped from TensorBoard if non-finite) and CUDA `vram=alloc/peak GiB`.
- Optional `fail_on_non_finite: true` aborts cleanly **before** saving a corrupted checkpoint.

---

## Live SM120 Bug Caught & Fixed (`Triton` JIT Annotations)

On the first live RTX PRO 6000 Blackwell (`arch=120`) launch, Triton raised:

```text
triton.compiler.errors.CompilationError: at 2:17:
def _silu_mul_fwd_kernel(
    gate_up_ptr: Any,
NameError("Cannot access global variable Any from within @jit'ed function.")
```

Triton's AST parser evaluates parameter type annotations inside the JIT kernel scope, so `Any` / `int` / `-> None` fail at compile time on CUDA. Removing non-`constexpr` annotations from `_silu_mul_fwd_kernel` and `_silu_mul_bwd_kernel` in [fused_silu_mul.py](../../src/helion/nn/layers/feedforward/fused_silu_mul.py) fixes compilation cleanly for SM120 (verified via CPU-safe `ASTSource` → TTIR compilation targeting `GPUTarget("cuda", 120, 32)`).

## Quick Launch Commands

```bash
# Pull latest fix and launch 7B Dense ELR Looped FP8 (auto-installs torchao/FA4/CCE)
./scripts/fp8_7B_looped.sh

# Launch 7B Dense Non-Looped FP8
./scripts/fp8_7B_non_looped.sh

# Skip dependency checks on restarts (auto-resumes from local/HF)
SKIP_DEPS=1 ./scripts/fp8_7B_looped.sh
```

## Honest Limits

- **No measured SM120 tok/s speedup yet:** The structural audit, `Float8Linear` skip invariants, `muon_8bit` routing, and SM120 Triton TTIR compilation are verified; steady-state RTX PRO 6000 Blackwell throughput vs BF16 will be added once the live run completes its initial window.
- **No static VRAM savings:** Dynamic `torchao` FP8 accelerates GEMMs while preserving FP32 master weights/grads for stability.
- **`cut-cross-entropy` 25.1.1 has no `return_lse`:** for z-loss, Helion rebuilds the exact log-sum-exp as `nll + h·W[y]` so the fast CCE kernel stays in use (gradients verified against the exact tiled path on CPU; not yet timed on SM120).
- **MoE experts remain BF16:** Expert FFNs inside `DeepSeekMoE` are not yet fused; the current RTX PRO 6000 FP8 configs target 7B Dense (looped and non-looped).
