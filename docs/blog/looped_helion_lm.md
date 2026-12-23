# Looped Transformers in Helion: Prelude, Recurrent Core, L2 Norms, and Opt-In Adaptive Halting

## Why

A standard Large Language Model (LLM) stacks many unique layers. Doubling depth doubles the number of weights you have to store and load into memory. **Looped (recurrent-depth) Transformers** take a different trade: keep a compact core of shared layers and apply them **multiple times** to refine the hidden state. You spend extra compute (floating-point operations, or FLOPs) while keeping parameter count nearly flat.

## What

On branch `feat/looped-helion-lm`, we added `LoopedHelionLM` (`@MODELS.register("looped_helion_lm")`):

- **Default architecture:** `Prelude (2 layers) -> Looped Core (4 shared layers x 8 loops) -> Coda (2 layers)` = **36 effective layers** using only **8 unique layers** (`+0.02%` extra parameters for `LoopStepEmbedding`).
- **Parameter-free input injection:** `InputInjection` supports `"add"` (default), `"linear"`, and `"gated"`.
- **Pre/post recurrent L2 normalization:** `L2Norm` runs before and after the shared recurrent core by default (`use_loop_l2_norm: true`, configurable off).
- **Truncated backpropagation through time (TBPTT):** gradients flow through the last **4 loops** by default (`truncated_bptt_steps: 4`, configurable; `null` for full BPTT).
- **Opt-in adaptive halting (disabled by default):** `HaltingGate`, `PonderLoss`, and `ExpectedLoopDepth` let tokens allocate variable loop depth (`use_adaptive_halting: true`, `ponder_loss_coeff > 0.0`).
- **Headline local CUDA `bf16` result (40 steps, ~6.17M params):** `HelionLM` reaches `loss=0.006` at `5,455 tok/s` (`150.7 MB` VRAM); `LoopedHelionLM` reaches `loss=1.593` at `2,042 tok/s` (`248.9 MB` VRAM, depth `8.00`); adaptive halting reaches `loss=1.738` at `2,066 tok/s` (`251.1 MB` VRAM, depth `2.14`).

## Architecture from Scratch

Imagine reading a tough math problem once (the **prelude**), then re-reading the same scratchpad eight times to check and refine your reasoning (the **looped core**), and finally writing a clean final answer (the **coda**).

```mermaid
flowchart LR
    T["Input Tokens (B, T)"] --> E["TokenEmbedding + RoPE"]
    E --> P["Prelude (2 unique DecoderBlocks)"]
    P -->|"anchor x_0"| I["InputInjection (add default)"]
    P -->|"state h_0"| I
    I --> S["LoopStepEmbedding (zero-init)"]
    S --> L1["Pre-Loop L2Norm"]
    L1 --> C["Shared Core (4 DecoderBlocks)"]
    C --> L2["Post-Loop L2Norm"]
    L2 -->|"repeat K=8 (TBPTT last 4)"| I
    L2 --> Co["Coda (2 unique DecoderBlocks)"]
    Co --> H["CausalLmHead (+ optional MtpHead)"]
```

*What to notice:* the prelude output `x_0` is re-injected on **every** loop iteration so the shared core never forgets the original prompt representation, and both `L2Norm` boundaries keep recurrent vector norms pinned to unit length (`||h||_2 = 1.0`).

### Tiny Worked Example: L2 Normalization

Take a single token vector `[3.0, 4.0]`:
- Its Euclidean (L2) length is `sqrt(3^2 + 4^2) = 5.0`.
- `L2Norm` divides by `5.0`, producing `[0.6, 0.8]` with length `sqrt(0.36 + 0.64) = 1.0`.
- Even if a recurrent core multiplies vectors by `1.5` on every loop, pre/post `L2Norm` prevents magnitudes from exploding after 8 or 32 iterations.

### Three Input-Injection Modes

At loop iteration `t`, we combine the recurrent state `h_t` with the original prelude output `x_0`:

1. **`add` (default, parameter-free):** `h_t + x_0` — simple residual anchor, zero extra weights.
2. **`linear` (Huginn / Recurrent-Depth style):** `Linear(2D -> D)([h_t, x_0])` — learns how to blend state and anchor.
3. **`gated`:** `g = sigmoid(Linear(2D -> D)([h_t, x_0]))`, then `g * h_t + (1 - g) * x_0`.

### Truncated Backpropagation Through Time (TBPTT)

Backpropagating through all 8 loops keeps 8× the intermediate activations in GPU memory. By setting `truncated_bptt_steps: 4`, Helion runs loops `0..3` under `torch.no_grad()` and detaches the hidden state at the boundary, then runs loops `4..7` with full gradients. Setting `truncated_bptt_steps: null` restores full BPTT across every loop.

### Opt-In Adaptive Halting (Unused by Default)

When `use_adaptive_halting: true`, a `HaltingGate` (`RMSNorm -> Linear(D, 1) -> sigmoid`, bias initialized to `-2.0`) predicts a per-token stopping probability `lambda_k` after each loop. The final iteration always absorbs any remaining probability mass, so `sum_k p_k = 1.0` holds identically. `PonderLoss` adds `coeff * KL(p || Geometric_truncated(prior_p))` to keep average loop depth near the prior, and `ExpectedLoopDepth` logs the mean depth.

## Measured Local Benchmark (RTX 3060, `bf16`, 40 steps)

Matched ~6.17M-parameter models (`V=1024`, `D=128`, `H=4`, `KV=2`, `FFN=256`, `8` routed + `1` shared MoE experts, `top_k=2`, `B=8`, `T=64`) on a single deterministic synthetic batch:

| Model | Params | Effective Depth | Loss (step 0 -> 39) | Throughput | Peak VRAM | Mean Depth |
| --- | --- | --- | --- | --- | --- | --- |
| `HelionLM` (8 unique) | 6,169,216 | 8 | `7.089 -> 0.006` | `5,455 tok/s` | `150.7 MB` | n/a |
| `LoopedHelionLM` (`2+4x8+2`, `add`, L2, TBPTT=4) | 6,170,240 | 36 | `7.071 -> 1.593` | `2,042 tok/s` | `248.9 MB` | `8.00` |
| `LoopedHelionLM` (adaptive, `ponder=0.01`) | 6,170,497 | up to 36 | `7.091 -> 1.738` | `2,066 tok/s` | `251.1 MB` | `2.14` |

*What to notice:* adding 4.5× effective depth costs only `+1,024` parameters (`+0.02%`) for fixed looping and `+1,281` parameters with the halting gate. In adaptive mode, `PonderLoss` (`prior_p=0.2`) actively pulled mean halting depth down to `2.14`.

## Honest Limitations & What Failed / Remains Open

- **Compute & VRAM on small runs:** Looping runs 36 effective layers instead of 8, so on this tiny synthetic memorization benchmark `LoopedHelionLM` is **~2.7× slower** (`2,042` vs `5,455 tok/s`), uses **+98 MB VRAM**, and converges slower than the non-looped baseline.
- **No full-scale pretraining yet:** Recurrent-depth gains primarily show up on held-out reasoning and parameter-constrained multi-billion-token runs, which have not been run on cloud GPUs yet.
- **Adaptive halting stays opt-in:** It is tested and wired into `StepRunner`, but `configs/models/looped_helion_lm.yaml` and `configs/recipes/pretrain_looped.yaml` keep `use_adaptive_halting: false` and `ponder_loss_coeff: 0.0`.
