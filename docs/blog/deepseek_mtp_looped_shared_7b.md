# Variant B: Looped Shared-Block DeepSeek-V3 MTP on Helion 7B (`2L`/Stage, `k = 2..5`)

## Why

[Variant A (Unrolled Chained MTP)](deepseek_mtp_unrolled_chained_7b.md) allocates a brand-new Transformer block for every future token offset (`t+2, t+3, ...`), so parameter count and optimizer memory grow linearly with horizon `D` (`+597.8M` params for `5` full-width `FFN = 8192` stages).

Helion 7B is already built around **ELR** (Enhanced Looped Reasoning) weight sharing. So we asked a natural question: **what if we keep just two heads total** — the original `lm_head` (`t+1`) plus **one single reused 2-layer MTP block** — and give harder future offsets more thinking depth by looping that shared block **`k(t+n) = n` times** (`t+2` loops `2×`, `t+3` loops `3×`, `t+4` loops `4×`, `t+5` loops `5×`)?

## What

**Variant B — Looped Shared-Block MTP** (`mtp.variant: looped`, with base `TrainConfig.mtp` defaulting to **`null`**):

- **Constant parameter overhead:** adds just **one** shared stage containing **`num_layers_per_stage = 2`** full-width (`FFN = 8192`, Feed-Forward Network) `DeepSeekMtpLayer` blocks plus tiny zero-initialized `offset_embed` (`(4, 3072)`) and `loop_embed` (`(5, 3072)`) tables — **`+220,250,624` params (`+3.25%` over `6.785B`)**, total **`7,005,298,688` params**.
- **Depth scales with difficulty:** predicting `t+2` runs `2` recurrent passes (`4` layer passes); `t+3` runs `3` (`6`); `t+4` runs `4` (`8`); `t+5` runs `5` (`10`) — **`14` block passes (`28` layer passes) total**.
- **100% old checkpoint compatibility:** `PartialCheckpointLoader` loads **`1,008 / 1,008`** base keys (`0` shape mismatches, `0` unexpected, **`22`** new MTP keys).
- **FP8 & Muon8Bit ready:** **`9`** new 2D linear layers (`220,200,960` Muon8Bit params) automatically convert to **FP8** (8-bit floating-point), while `offset_embed`, `loop_embed`, and norms (`49,664` params) stay in high precision with AdamW (matched automatically by `"embed"` and `"norm"` skip tags).

![Variant B: Looped Shared-Block MTP (2L/Stage, k = 2..5, FFN = 8192)](assets/deepseek_mtp_looped_shared_diagram.jpg)
*Notice the anchor blend loop on Head 2: every repeated iteration blends `0.5 * (state + base) + loop_embed[loop_idx]` before running the stacked 2-layer `FFN = 8192` block, so the shared stage refines its prediction instead of drifting, while all four offsets score through the existing `lm_head.weight` via Fused **CE** (Cross-Entropy).*

### All 4 Variants Side by Side

![Helion 7B DeepSeek-Style MTP Extensions — All 4 Variants](assets/deepseek_mtp_7b_variants_diagram.jpg)
*Compare Variant B's constant `+220.3M` footprint (`28` layer passes across `t+2..t+5`) with [Variant A's](deepseek_mtp_unrolled_chained_7b.md) `5` separate `1`-layer stages (`+597.8M`) and [Variant C's ELR-conditioned variants](deepseek_mtp_elr_conditioned_7b.md).*

## How the Recurrent Anchor Blend Works

Repeating one 2-layer stage 5 times directly (`state = block(state)`) risks state drift and activation blow-up. Following Helion's recurrent-depth discipline, `DeepSeekMtpStage._run_standard_loops` anchors every iteration back to the fused input `base`:

```python
        state: Tensor | None = None
        for loop_idx in range(num_loops):
            step_in = base if loop_idx == 0 else 0.5 * (state + base)  # (B, T, D)
            if loop_embed is not None:
                step_vec = loop_embed.weight[loop_idx].view(1, 1, -1)  # (1, 1, D)
                step_in = step_in + step_vec  # (B, T, D)
            state = self.apply_block(step_in)  # (B, T, D)
        assert state is not None
        return state  # (B, T, D)
```

Because `offset_embed` and `loop_embed` are **zero-initialized**, at step `0` the stage starts as a clean unshifted DeepSeek MTP block and gradually learns offset-specific and iteration-specific conditioning during Phase 1 warmup (`new_param_warmup_steps: 1000`).

## Config-Driven Selection (Default: `mtp: null`)

```yaml
  mtp:
    variant: looped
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
  new_param_warmup_steps: 1000
```

At runtime, `DeepSeekMtpAttacher.attach()` inserts `deepseek_mtp` directly before `lm_head` without altering a single key of the existing `embed`, `prelude`, `core`, `coda`, `final_norm`, or `lm_head` modules. Standalone YAML pairs live under `configs/models/helion_7b_mtp/` and `configs/training/pretrain/helion_7b_mtp/`.

## Exact Measured Numbers (Meta 7B Audit)

| Metric | Base 7B (`mtp: null`) | Variant A (`chained`, `1L`) | Variant B (`looped`, `2L`, `k=2..5`) |
| --- | --- | --- | --- |
| Total unique params | `6,785,048,064` | `7,382,814,464` (`+8.81%`) | **`7,005,298,688`** (**`+3.25%`**) |
| New MTP params | `0` | `+597,766,400` | **`+220,250,624`** |
| `state_dict` keys | `1,008` | `1,068` (`60` new) | **`1,030`** (**`22` new**) |
| FP8 / BF16-kept linears | `0 / 0` | `25 / 0` | **`9 / 0`** |
| Muon8Bit / AdamW new params | `0 / 0` | `597,688,320 / 78,080` | **`220,200,960 / 49,664`** |
| `torch.compile` leaves | `0` | `35` | **`11`** |
| Horizons predicted | `t+1` | `t+1..t+6` | `t+1..t+5` |
| MTP layer passes per step | `0` | `5` (`5×1×1`) | **`28`** (`(2+3+4+5)×2`, `14` block) |

*(Both variants report `mtp/loss_ce`, `mtp/perplexity`, `mtp/bits_per_byte`, `mtp/loss_ratio`, `mtp/offset_loss/<n>`, and `mtp/offset_perplexity/<n>` every 25 steps via `MtpQualityMetric` with zero extra host syncs in `_micro_step`.)*

## Honest Limits

- **Higher FLOPs than Variant A:** despite using **`2.7×` fewer new parameters** (`220.3M` vs `597.8M`), Variant B executes **`28` full-width `FFN = 8192` layer passes** (`14` 2-layer block passes) per forward/backward step (checkpointed per offset via `use_reentrant=False`).
- **Fixed `0.5` blending vs learned ELR gating:** Variant B uses a constant `0.5 * (state + base)` blend and simple additive `loop_embed`. For learned **RMS** (Root Mean Square) entry modulation, low-rank **AdaLN** (Adaptive Layer Normalization) sublayer adapters, and adaptive delta exit gating, see [Variant C: ELR-Conditioned MTP](deepseek_mtp_elr_conditioned_7b.md).
- **No full 7B GPU quality ablation yet:** validation **PPL** (Perplexity) and speculative-decoding acceptance rates remain open GPU benchmarks.
