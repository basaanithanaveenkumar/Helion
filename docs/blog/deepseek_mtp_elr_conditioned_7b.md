# Variant C: ELR-Conditioned DeepSeek-V3 MTP on Helion 7B (`elr_looped` Default & `elr_chained`)

## Why

[Variant B (Looped Shared-Block MTP — Multi-Token Prediction)](deepseek_mtp_looped_shared_7b.md) keeps parameter overhead tiny (`+220.3M`, `+3.25%`) by reusing a single 2-layer block across `k = 2, 3, 4, 5`, but its recurrence control is static: a hardcoded `0.5 * (state + base)` blend plus a simple additive `loop_embed` vector.

Helion 7B's own trunk already solves recurrent-depth conditioning using four battle-tested **ELR** (Enhanced Looped Reasoning) primitives:
1. `LoopConditioner` — sinusoidal `(i / k, k / K_max)` loop-step and loop-budget **MLP** (Multi-Layer Perceptron).
2. `EntryModulation` — conditioned **RMS** (Root Mean Square) scaling, input anchor re-injection, and optional shift `μ_e(c_i)`.
3. `LoopConditionedSublayer` — per-sublayer **AdaLN** (Adaptive Layer Normalization) scale/shift + gated low-rank adapter (`rank = 256`) + conditioned residual.
4. `AdaptiveDeltaUpdate` — learned state gate `β` and exact `π` exit factor `(π + exit_gate(c_i)) * β * (candidate - state)`.

We asked: **what happens when we bring those exact four ELR layers directly into DeepSeek-V3 MTP — both for looped shared-block MTP (`elr_looped`) and unrolled chained MTP (`elr_chained`) — without duplicating a single line of ELR math?**

## What

This post introduces **Variant C — ELR-Conditioned DeepSeek-V3 MTP** in two config-selectable forms (while base `TrainConfig.mtp` remains **`null`** so untouched 7B runs stay bit-exact):

- **`elr_looped` (Default `DeepSeekMtpConfig.variant` when MTP is enabled):** 1 shared 2-layer `FFN = 8192` (**FFN** — Feed-Forward Network) stage looped `k = [2, 3, 4, 5]` across `t+2..t+5` with all four ELR modules (`LoopConditioner` + `EntryModulation` + `LoopConditionedSublayer` + `AdaptiveDeltaUpdate`).
  - Measured 7B cost: `6,785,048,064` → **`7,033,994,752`** params (**`+248,946,688` / `+3.67%`** — only **`+28.7M`** over plain `looped`!), **`56`** new `state_dict` keys, **`9`** **FP8** (8-bit floating-point) linears + **`31`** **BF16** (16-bit Brain Floating Point) / **FP32** (32-bit Floating Point)-kept ELR linears, **`17`** `torch.compile` leaves.
- **`elr_chained` (Optional unrolled ELR):** 5 separate 1-layer `FFN = 8192` stages across `t+2..t+6` with `LoopConditioner` (encoding `stage / 5`), `LoopConditionedSublayer`, and `AdaptiveDeltaUpdate` (`π = 1.0`). Omits `EntryModulation` since each stage runs `k = 1` pass.
  - Measured 7B cost: `6,785,048,064` → **`7,433,152,768`** params (**`+648,104,704` / `+9.55%`**), **`128`** new `state_dict` keys, **`25`** FP8 linears + **`64`** BF16/FP32-kept ELR linears, **`46`** `torch.compile` leaves.
- **100% old checkpoint compatibility:** both forms match **`1,008 / 1,008`** base trunk keys with `0` mismatches and `0` unexpected keys.
- **Zero-change FP8, Muon8Bit & compile routing:** naming the wrappers `attn_cond`, `ffn_cond`, `loop_conditioner`, `entry_modulation`, and `adaptive_delta` automatically excludes them from FP8 quantization and Muon Newton-Schulz updates (keeping them in **BF16**/**FP32** with AdamW) and registers them in `CompileTargets`.

![Variant C: ELR-Conditioned DeepSeek-V3 MTP](assets/deepseek_mtp_elr_conditioned_diagram.jpg)
*Compare `elr_looped` (left, default MTP: all 4 ELR modules wrapped around one shared 2-layer `FFN = 8192` stage) with `elr_chained` (right: `LoopConditioner` + `LoopConditionedSublayer` + `AdaptiveDeltaUpdate` across 5 unrolled `1`-layer stages).*

### All 4 Variants Side by Side

![Helion 7B DeepSeek-Style MTP Extensions — All 4 Variants](assets/deepseek_mtp_7b_variants_diagram.jpg)
*Overview comparing `chained`, `looped`, `elr_looped` (default MTP), and `elr_chained` on the untouched `6,785,048,064`-parameter Helion 7B trunk.*

## How Step 0 Stays Exact (From Scratch)

Think of each ELR conditioning layer as a dimmer knob wired to **0** at initialization:

- `LoopConditionedSublayer` zero-initializes `scale`, `shift`, `out`, and `gate` so at step `0`, `tokens + (1 + 0) * op(norm(tokens))` behaves identically to a plain pre-norm Transformer layer (`DeepSeekMtpLayer`).
- `EntryModulation` zero-initializes `scale`, `reinject`, and optional `shift`, starting as pure RMS-normalized `s_tilde = state + base` on loops `i >= 2` (and `loop1_scale * s_tilde` on loop `1`).
- `AdaptiveDeltaUpdate` zero-initializes `w_beta` and `exit_gate` (with `γ = 0`, `softplus(0) ≈ 0.693`), giving exact `π = 1.0` on loop `1` and `π = 0.0` on loops `i >= 2`.

During step `0`, gradients flow into `exit_gate` (and `scale`/`shift`/`out`/`gate` inside `elr_chained` / loop `1`). Once the very first optimizer step nudges `exit_gate` away from zero, gradients flow through `loop_conditioner` and `entry_modulation` automatically — verified by our blind unit tests (`tests/nn/blocks/heads/test_deepseek_mtp_stage.py` and `test_deepseek_mtp_head.py`).

## Real Code Highlights

### `DeepSeekMtpStage._run_elr_loops`

```python
        if entry_modulation is None and num_loops == 1:
            # Chained ELR: position-conditioned single block with pi=1 delta transition.
            c_i = loop_conditioner(stage_index + 1, total_stages)  # (1, 1, C)
            candidate = self.apply_block(base, cond=c_i)  # (B, T, D)
            return adaptive_delta(base, candidate, base, c_i, loop_idx=1)  # (B, T, D)
        if entry_modulation is None:
            raise ValueError("entry_modulation is required when num_loops > 1 in ELR mode.")
        state = base  # (B, T, D)
        for loop_idx in range(1, num_loops + 1):
            c_i = loop_conditioner(loop_idx, num_loops)  # (1, 1, C)
            s_tilde = state + base  # (B, T, D)
            z_i = entry_modulation(s_tilde, base, c_i, loop_idx=loop_idx)  # (B, T, D)
            candidate = self.apply_block(z_i, cond=c_i)  # (B, T, D)
            state = adaptive_delta(state, candidate, s_tilde, c_i, loop_idx=loop_idx)  # (B, T, D)
        return state  # (B, T, D)
```

### Opt-In YAML (`elr_looped`, Default When `mtp` Is Set)

```yaml
  mtp:
    variant: elr_looped
    num_offsets: 4
    ffn_hidden_dim: 8192
    num_layers_per_stage: 2
    loop_counts: [2, 3, 4, 5]
    loss_coeff: 0.3
    use_qk_norm: true
    norm_eps: 1.0e-06
    dropout: 0.0
    use_bias: false
    use_fused_projections: true
    d_cond: 256
    low_rank: 256
    entry_shift: true
    loop1_scale: 1.0
  new_param_warmup_steps: 1000
```

Standalone YAML pairs live at `configs/models/helion_7b_mtp/dense_looped_k1_8_mtp_elr_looped.yaml` and `dense_looped_k1_8_mtp_elr_chained.yaml` (plus matching training recipes under `configs/training/pretrain/helion_7b_mtp/`).

## Exact Measured Numbers (Meta 7B Audit — All 4 Variants)

| Metric | Base (`mtp: null`) | A: `chained` | B: `looped` | **C1: `elr_looped`** *(default)* | C2: `elr_chained` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Total params | `6,785,048,064` | `7,382,814,464` | `7,005,298,688` | **`7,033,994,752`** | `7,433,152,768` |
| New MTP params | `0` | `+597,766,400` | `+220,250,624` | **`+248,946,688`** | `+648,104,704` |
| Overhead vs 7B | `0.00%` | `+8.81%` | `+3.25%` | **`+3.67%`** | `+9.55%` |
| Keys (`1,008` base + new) | `1,008` | `1,068` (`+60`) | `1,030` (`+22`) | **`1,064` (`+56`)** | `1,136` (`+128`) |
| Stages × Layers/stage | `0` | `5 × 1` | `1 × 2` | **`1 × 2`** | `5 × 1` |
| Layer passes (`k`) | `0` | `5` (`[1,1,1,1,1]`) | `28` (`[2,3,4,5]`) | **`28` (`[2,3,4,5]`)** | `5` (`[1,1,1,1,1]`) |
| FP8 / BF16-kept linears | `0 / 0` | `25 / 0` | `9 / 0` | **`9 / 31`** | `25 / 64` |
| Muon8Bit new params | `0` | `597,688,320` | `220,200,960` | **`220,200,960`** | `597,688,320` |
| AdamW new params | `0` | `78,080` | `49,664` | **`28,745,728`** | `50,416,384` |
| `torch.compile` leaves | `0` | `35` | `11` | **`17`** | `46` |

## Honest Limits

- **No 7B GPU training curve yet:** this PR verifies architecture, routing, checkpoint parity (`1,008 / 1,008`), blind unit/integration tests, and gradient flow — real **PPL** (Perplexity), **BPB** (Bits-Per-Byte), `mtp/offset_loss/<n>`, and speculative-decoding acceptance gains require a GPU run on the RTX PRO 6000.
- **Step-0 zero-gradient note:** because `LoopConditionedSublayer` and `AdaptiveDeltaUpdate` zero-initialize their gating heads for exact step-0 parity, `loop_conditioner` and `entry_modulation` see `0.0` gradients specifically on step `0` before the first update moves `exit_gate` off zero.
- **Extra AdamW state for ELR adapters:** `elr_looped` adds `28.75M` AdamW-managed parameters (`~57.5 MB` in 8-bit AdamW) and `31` small BF16/FP32 linear ops on top of `looped`, which slightly increases per-step overhead relative to unconditioned `looped`.
