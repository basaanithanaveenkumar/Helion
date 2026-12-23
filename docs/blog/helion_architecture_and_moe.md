# Helion Architecture: Pre-RMSNorm, QK-Norm, RoPE, DeepSeekMoE, and Heads

## Why
Modern open frontier **Large Language Models (LLMs)** do not just scale up the original 2017 Transformer—they change normalization, positional encoding, feedforward sparsity, and output heads to keep gradients stable and inference fast. Helion implements these choices as small, registered, single-class PyTorch modules so beginners can read every tensor shape step by step and researchers can swap variants cleanly via YAML.

## What
`HelionLM` (`src/helion/nn/models/llm/helion_lm.py`) combines:
- **Normalization (default on):** **Pre-RMSNorm** before attention and feedforward sublayers, **QK-Norm** inside **Grouped-Query Attention (GQA)**, and a **Final RMSNorm** inside the output head.
- **Positional Encoding:** **Rotary Positional Embedding (RoPE)** by default, with deterministic **Sinusoidal Positional Encoding** kept as a config option (`positional_encoding: sinusoidal`) for side-by-side learning.
- **Sparse Feedforward:** **DeepSeekMoE** (fine-grained routed **SwiGLU** experts + always-on shared experts) with **auxiliary-loss-free bias balancing** plus an optional small sequence-level auxiliary loss.
- **Output Heads:** Default **Causal LM Head** (`causal_lm_head`), plus an optional **Meta/Gloeckle parallel Multi-Token Prediction (MTP) Head** (`mtp_head`, offsets `n = 1..4`).
- **Activation-Blowup Guards (default off):** Optional `ZLoss` (`z_loss_coeff: 0.0`) and attention-logit soft-capping (`logit_softcap: null`), both covered by diagnostic unit tests.

Three named model configs ship under `configs/models/`:

| Config | Model Dim | Layers (Dense First) | Heads (Q / KV) | Routed / Active / Shared Experts | Positional Encoding |
| --- | ---: | ---: | ---: | ---: | --- |
| `helion_smoke.yaml` (~20M) | 256 | 4 (1 dense) | 8 / 2 | 16 / 2 / 1 | `rope` |
| `helion_proxy_100m.yaml` | 768 | 12 (1 dense) | 12 / 4 | 32 / 2 / 1 | `rope` |
| `deepseek_v4_pro_moe.yaml` | 4096 | 32 (3 dense) | 32 / 8 | 384 / 6 / 1 | `rope` |

## Ideas from Scratch

### 1. Pre-RMSNorm, QK-Norm, and Final RMSNorm
**Root Mean Square Normalization (RMSNorm)** rescales each token vector by its root-mean-square magnitude (computed in `float32` for stability) and multiplies by a learned weight—skipping the mean subtraction of LayerNorm for simplicity and speed.

- **Pre-RMSNorm** normalizes the input *before* attention and *before* the feedforward block, keeping the residual highway clean so gradients flow straight back to early layers.
- **QK-Norm** normalizes query (`Q`) and key (`K`) heads right before the dot product `Q @ K^T`, stopping attention logits from growing unboundedly as weights scale up.
- **Final RMSNorm** stabilizes the final hidden state immediately before projecting to vocabulary logits.

### 2. RoPE (Default) vs Sinusoidal Positional Encoding
Attention by itself treats tokens like an unordered bag. **Sinusoidal PE** adds a fixed wave vector to each token embedding at position `pos` (easy to inspect and teach). **RoPE** instead rotates pairs of numbers inside each `Q` and `K` vector by an angle proportional to position, so the dot product between token `i` and token `j` naturally depends on their *relative distance* `i - j`.

### 3. DeepSeekMoE: Fine-Grained Routed + Shared Experts
In a dense Transformer, every token runs through the same huge feedforward network. In a **Mixture of Experts (MoE)**, we split that network into many smaller **SwiGLU** experts. A tiny `TopKRouter` scores each expert with a sigmoid gate and sends each token to the top `K` routed experts—plus `1` **shared expert** that *every* token always passes through to capture common knowledge.

```mermaid
flowchart TD
    X["Normalized hidden states (B, T, D)"] --> S["Shared SwiGLU Expert (always active)"]
    X --> R["TopKRouter (sigmoid + expert_bias)"]
    R --> E["Top-K Fine-Grained Routed Experts (e.g. 2/16 or 6/384)"]
    S --> A["Sum: shared_out + weighted routed_out"]
    E --> A
```
*Notice:* `expert_bias` is a non-gradient buffer used only for top-K *selection* (`bias += rate * sign(target_load - load)`). This **auxiliary-loss-free balancing** spreads tokens evenly across experts without fighting the main language-modeling gradient.

### 4. Causal LM Head vs Meta-Style Parallel MTP Head
- **Default Causal LM Head:** `hidden_states -> RMSNorm -> Linear(d, V, bias=False) -> logits`. Softmax lives inside cross-entropy during training and inside sampling during inference.
- **Optional MTP Head (`use_mtp_head: true`):** Following Gloeckle et al. (2024), independent parallel trunks predict offsets `n = 1..4` simultaneously from the shared normalized hidden state, while the normal LM head remains the default.

### 5. Activation-Blowup Guards (Off by Default)
- **Attention-logit soft-capping** (`logit_softcap`): applies `cap * tanh(scores / cap)` before masking/softmax so `attention_logit_max` stays strictly bounded `<= cap`.
- **Z-Loss** (`z_loss_coeff`): adds `coeff * mean(logsumexp(logits)^2)` to penalize drifting logit magnitudes. Both remain off by default (`null` / `0.0`) so you only pay for them if diagnostics show growth.

## Limitations & Open Work
- MoE routing runs a clear, readable Python loop over experts rather than fused grouped-GEMM or MegaBlocks CUDA kernels; the `deepseek_v4_pro_moe.yaml` (`384/6/1`) config is validated as a recipe/architecture spec, not runnable on a single 12 GB GPU.
- `HelionLM` executes eager PyTorch layers (no `torch.compile` wiring yet in `Trainer`).
- DFlash / FlashAttention git submodules and FP8/FP4 quantization are intentionally excluded per project scope.
