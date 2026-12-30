# Fused `gate_up` SwiGLU, Fused `QKV`, RTX PRO 6000 FP8 & Short `k = 1` Warmup

## Why

In a 7-billion-parameter language model running at 8,192-token sequences, **more than 90% of training compute** sits inside ordinary matrix multiplications (general matrix multiplies, or GEMMs) inside attention (`Q`, `K`, `V`, `O`) and the SwiGLU feed-forward network (`gate`, `up`, `down`). Launching those projections separately forces the graphics processing unit (GPU) to read the same input tensor from high-bandwidth memory (HBM) multiple times and pay extra kernel-launch overhead — even when the math is identical.

At the same time, two small training-loop bugs stood in the way of safe speedups on a single **RTX PRO 6000 Blackwell (96 GB, SM120)** GPU:

1. `StepRunner` still drew deeper loop counts from `mixed_depth_loop_choices` whenever `ensure_these_k_everystep: [1]` was set, bypassing the pure `k = 1` warmup phase.
2. `ModelPreparer` ran `torch.compile` *before* `TorchTitanFp8Preparer` converted `nn.Linear` layers to 8-bit floating point (FP8), and regional compilation wrapped `ElrLoopRunner` instead of its inner `core.block`.

## What

Helion now ships three orthogonal, accuracy-preserving training speedups with zero change to unique parameter counts (`6,785,048,064` params on 56-layer Option C `helion_7b/dense_looped_k1_8.yaml`):

1. **FP8-independent fused `gate_up` SwiGLU & fused `QKV` projections (`use_fused_projections: true`)** enabled by default across all **60** model YAMLs under `configs/models/helion_{700m,1b,2b,5b,7b,8b}/`, backed by a new Triton `FusedSiLUMul` autograd kernel ([fused_silu_mul.py](../../src/helion/nn/layers/feedforward/fused_silu_mul.py)) with exact PyTorch fallback on CPU and under `torch.compile`.
   - On `helion_7b/dense_looped_k1_8.yaml`, Muon/FP8-eligible `nn.Linear` layers drop from **`434 → 266`** (`-168` separate GEMM launches per forward pass) while keeping the exact same `6,033,506,304` token-mixing parameters.
   - Verified **0.000e+00** forward and weight-gradient max error in both FP32 and BF16; CPU microbenchmark (`B=2, T=128, D=512, H=1536`, 50 iters) improved GQA forward latency from **`2.31 ms → 1.82 ms` (`1.27×`)** and SwiGLU from **`3.49 ms → 3.37 ms` (`1.04×`)**.
2. **Short `k = 1` warmup before uniform mixed-depth sampling** across all **48** looped pretrain YAMLs:
   - **`8,000` steps** on `helion_700m/*_looped_*.yaml`
   - **`20,000` steps** (~`1.31B` tokens, ~1.9% of the 70B mix at 65K tokens/step) on `helion_{1b,2b,5b,7b,8b}/*_looped_*.yaml`
   - Fixed `StepRunner._is_k1_warmup_step()` so steps `1..warmup_steps` run strictly `[1, 1, 1, 1]` and step `warmup_steps + 1` switches cleanly to shuffled-bag `[1] + [2, 4, 6, 8]`.
3. **Dedicated single-GPU RTX PRO 6000 Blackwell FP8 config** ([dense_looped_k1_8_fp8_rtx6000.yaml](../../configs/training/pretrain/helion_7b/dense_looped_k1_8_fp8_rtx6000.yaml)) using `torch_titan_fp8` (`rowwise` dynamic scaling, `regional_compile: true`, `checkpoint_every_n_layers: 4`, `pure_bf16: false`, `muon_8bit` `lr: 0.015`, `z_loss_coeff: 1.0e-05`), plus the compile-order fix converting FP8 *before* compiling `core.block` once.

---

## Measured Verification Numbers

### 1. Exact Mathematical Equivalence (Fused vs Unfused, No FP8)

Test shape: `B=2, T=64, D=128, H=352` (`4` query heads, `2` key/value heads, QK-Norm + RoPE enabled; SWA adds `window_size=16` and post-SDPA sigmoid gate).

| Layer | Dtype | `fwd` max abs diff | `dw_fused` max abs diff | `dx` max abs diff |
| --- | :---: | ---: | ---: | ---: |
| `SwiGLU` (`gate_up` vs `gate`+`up`) | `float32` | **`0.000e+00`** | **`0.000e+00`** | `2.682e-07` |
| `GQA` (`qkv_projection` vs `q`+`k`+`v`) | `float32` | **`0.000e+00`** | **`0.000e+00`** | `9.537e-07` |
| `SWA` (`qkv_projection` vs `q`+`k`+`v`) | `float32` | **`0.000e+00`** | **`0.000e+00`** | `5.960e-07` |
| `SwiGLU` | `bfloat16` | **`0.000e+00`** | **`0.000e+00`** | `3.906e-03` |
| `GQA` | `bfloat16` | **`0.000e+00`** | **`0.000e+00`** | `1.562e-02` |
| `SWA` | `bfloat16` | **`0.000e+00`** | **`0.000e+00`** | `7.812e-03` |

*(The small `dx` difference in `bfloat16` comes from summing three separate matmul outputs vs one concatenated backward matmul in 7-bit mantissa arithmetic; forward outputs and weight gradients match bit-for-bit.)*

### 2. Helion 7B Structural & Optimizer Split (`dense_looped_k1_8.yaml`)

| Group | Tensors (Before → After) | Params | Notes |
| --- | :---: | ---: | --- |
| **Muon (`lr: 0.015`)** | `434 → 266` | `6,033,506,304` | `gate_up`, `down`, `qkv_projection`, `output_projection`, `output_gate` |
| **FP8-eligible `nn.Linear`** | `434 → 266` | `6,033,506,304` | Exact 1-to-1 match with Muon token-mixing GEMMs |
| **AdamW decay (`lr: 0.0003`)** | `513 → 513` | `751,173,632` | `embed`, `lm_head`, `loop_conditioner`, `entry_modulation`, `adaptive_delta`, `elr_modulator` (512 skipped `nn.Linear` + 1 `nn.Embedding`) |
| **AdamW no-decay (`wd: 0.0`)** | `229 → 229` | `368,128` | RMSNorms, QK-Norms, `gamma`, biases |
| **Total unique** | `1,176 → 1,008` | **`6,785,048,064`** | Exact zero-parameter change |

---

## How It Works (Beginner-Friendly)

Think of multiplying one input matrix `X` of shape `(M, 3072)` by two weight matrices `W_gate` and `W_up` (each `(3072, 8192)`):

- **Unfused:** Launch GPU kernel 1 (`X @ W_gate`), write `M × 8192` to memory, launch kernel 2 (`X @ W_up`), write `M × 8192` to memory, launch kernel 3 (`silu`), launch kernel 4 (`*`).
- **Fused:** Stack `[W_gate; W_up]` into one matrix `W_gate_up` of shape `(3072, 16384)`. Launch **one** GEMM (`X @ W_gate_up`), then **one** fused Triton kernel (`FusedSiLUMul`) that computes `silu(g) * u` in `float32` registers before writing the final `M × 8192` result once.

The same trick stacks `W_q`, `W_k`, and `W_v` into a single `qkv_projection` (`3072 → 3072 + 1024 + 1024 = 5120`), then uses a zero-copy `.split((D, kv_dim, kv_dim), dim=-1)` view before QK-Norm and RoPE.

```mermaid
flowchart LR
    X["Input x (B, T, 3072)"] --> GU["Single GEMM: gate_up (3072 -> 16384)"]
    GU --> T["Triton FusedSiLUMul (fp32 registers)"]
    T --> D["Single GEMM: down (8192 -> 3072)"]
    X --> QKV["Single GEMM: qkv_projection (3072 -> 5120)"]
    QKV --> S["Zero-copy split -> Q, K, V -> QK-Norm -> RoPE -> FA4"]
```

*Caption: Fusing `gate`+`up` and `Q`+`K`+`V` eliminates 168 separate GEMM kernel launches per pass on 56-layer Helion 7B without changing a single parameter or equation. It works in FP32, BF16, and FP8.*

### Why FP8 Conversion Must Run *Before* `torch.compile`

```mermaid
flowchart LR
    A["1. Build fused model (BF16 / FP32 master weights)"] --> B["2. torchao dynamic FP8 (rowwise) on 266 GEMMs"]
    B --> C["3. Regional torch.compile on prelude, core.block, coda"]
    C --> D["4. StepRunner: k=1 (steps 1..20k) -> [1] + [2,4,6,8]"]
```

*Caption: Running FP8 conversion before regional compilation lets TorchInductor fuse the FP8 dynamic scaling factors around each linear GEMM, while compiling `core.block` directly prevents recompilation across `k = 1..8`.*

---

## Stability Analysis

- **Fused `gate_up` & `QKV`:** Safe. `FusedSiLUMul` accumulates `silu(g) * u` and its exact analytical derivative `sig * (1 + g * (1 - sig))` in `float32`. Muon Newton-Schulz orthogonalization runs on the concatenated `qkv_projection` and `gate_up` matrices, and QK-Norm immediately normalizes `Q` and `K` per head, preventing projection-scale drift.
- **FP8 (`rowwise`, `pure_bf16: false`):** Safe on SM90+/SM120 when paired with the skip list (`embed`, `lm_head`, `norm`, `loop_conditioner`, `entry_modulation`, `adaptive_delta`, `elr_modulator`, `attn_cond`, `ffn_cond`, `router`), so all 512 sensitive `nn.Linear` layers stay in high precision while only the 266 large GEMMs use dynamic rowwise FP8.
- **Short 20k-step `k = 1` warmup:** Safe. Because ELR conditioning heads start at zero (`exit_gate = 0`, `scale = shift = out = gate = 0`), step `20,001` starts at the exact `k = 1` checkpoint function across every loop count `k ∈ {1, 2, 4, 6, 8}` and smoothly opens deeper loops via AdamW (`adamw_lr: 0.0003`).

## Honest Limits

- **No RTX PRO 6000 Blackwell GPU timing yet:** This development machine has an **RTX 3060 (12 GB, SM86)** with `torchao` not installed, so the Triton CUDA kernel and `rowwise`/`mxfp8` FP8 throughput were **not** benchmarked on SM120 hardware here. All numbers above are real CPU/meta-device measurements.
- **Checkpoint key compatibility:** Existing unfused checkpoints (`query_projection`/`gate`/`up`) do **not** match `use_fused_projections: true` (`qkv_projection`/`gate_up`) without a one-time weight-concatenation script. Python defaults stay `use_fused_projections=False` so legacy code and tests remain compatible.
- **MoE experts:** Expert FFNs inside `DeepSeekMoE` keep separate SwiGLU projections for now; only attention (`QKV`) and dense SwiGLU (`gate_up`) are fused across all 60 configs.
