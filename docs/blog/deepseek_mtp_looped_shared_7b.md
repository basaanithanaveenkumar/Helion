# Variant B: Looped Shared-Block DeepSeek-V3 MTP on Helion 7B (2 Heads, `k = 2..5`)

## Why

[Variant A (Unrolled Chained MTP)](deepseek_mtp_unrolled_chained_7b.md) allocates a brand-new Transformer block for every future token offset (`t+2, t+3, ...`), so parameter count and optimizer memory grow linearly with horizon `D`.

Helion 7B is already built around **ELR** (Enhanced Looped Reasoning) weight sharing. So we asked a natural question: **what if we keep just two heads total** — the original `lm_head` (`t+1`) plus **one single reused MTP Transformer block** — and give harder future offsets more thinking depth by looping that shared block **`k(t+n) = n` times** (`t+2` loops `2×`, `t+3` loops `3×`, `t+4` loops `4×`, `t+5` loops `5×`)?

## What

**Variant B — Looped Shared-Block MTP** (`mtp.variant: looped`, with base default **`mtp: null`**):

- **Constant parameter overhead:** adds just **one** full-width (`FFN = 8192`) MTP block + tiny zero-initialized `offset_embed` (`(4, 3072)`) and `loop_embed` (`(5, 3072)`) tables — **`+119,580,928` params (`+1.76%` over `6.785B`)**, total **`6,904,628,992` params**.
- **Depth scales with difficulty:** predicting `t+2` runs `2` recurrent passes; `t+3` runs `3`; `t+4` runs `4`; `t+5` runs `5` (`2 + 3 + 4 + 5 = 14` shared-block passes total).
- **100% old checkpoint compatibility:** `PartialCheckpointLoader` loads **`1,008 / 1,008`** base keys (`0` shape mismatches, `0` unexpected, **`14`** new MTP keys).
- **FP8 & Muon8Bit ready:** `5` new 2D linear layers (`119,537,664` Muon8Bit params) automatically convert to **FP8** (8-bit floating-point), while `offset_embed`, `loop_embed`, and norms (`43,264` params) stay in high precision with AdamW (matched automatically by `"embed"` and `"norm"` skip tags).

![Variant B: Looped Shared-Block MTP (2 Heads, k = 2..5)](assets/deepseek_mtp_looped_shared_diagram.jpg)
*Notice the anchor blend loop on Head 2: every repeated iteration blends `0.5 * (state + base) + loop_embed[loop_idx]` so the shared `FFN = 8192` block refines its prediction instead of drifting or exploding, while all four offsets score through the existing `lm_head.weight` via Fused **CE** (Cross-Entropy).*

### Side-by-Side Overview With Variant A

![Helion 7B DeepSeek-Style MTP Extensions](assets/deepseek_mtp_7b_variants_diagram.jpg)
*Compare Variant B's constant `~119.6M` footprint (`14` total shared-block passes across `t+2..t+5`) with [Variant A's](deepseek_mtp_unrolled_chained_7b.md) `5` separate compact blocks (`~409M` params across `t+2..t+6`).*

## How the Recurrent Anchor Blend Works

Repeating one Transformer block 5 times directly (`state = block(state)`) risks state drift and activation blow-up. Following Helion's recurrent-depth discipline, `DeepSeekMtpStage` anchors every iteration back to the fused input `base`:

```python
        # Step 1: fuse previous hidden state and shifted next-token embedding.
        anchor = self.fuse_inputs(prev_hidden, shifted_embed)  # (B, T, D)
        # Step 2: optionally add per-offset conditioning vector.
        base = anchor + offset_vec if offset_vec is not None else anchor  # (B, T, D)
        # Step 3: apply the Transformer block num_loops times with anchor blending on loop > 0.
        state: Tensor | None = None
        for loop_idx in range(num_loops):
            step_in = base if loop_idx == 0 else 0.5 * (state + base)  # (B, T, D)
            if loop_embed is not None:
                step_vec = loop_embed.weight[loop_idx].view(1, 1, -1)  # (1, 1, D)
                step_in = step_in + step_vec  # (B, T, D)
            state = self.apply_block(step_in)  # (B, T, D)
        assert state is not None
        # Step 4: normalize stage output before chaining or scoring.
        return self.out_norm(state)  # (B, T, D)
```

Because `offset_embed` and `loop_embed` are **zero-initialized**, at step `0` the stage starts as a clean unshifted DeepSeek MTP block and gradually learns offset-specific and iteration-specific conditioning during Phase 1 warmup (`new_param_warmup_steps: 1000`).

## Config-Driven Selection (Default: `mtp: null`)

```yaml
  mtp:
    variant: looped
    num_offsets: 4
    ffn_hidden_dim: 8192
    loop_counts: [2, 3, 4, 5]
    loss_coeff: 0.3
    use_qk_norm: true
    norm_eps: 1.0e-06
    dropout: 0.0
    use_bias: false
    use_fused_projections: true
  new_param_warmup_steps: 1000
```

At runtime, `DeepSeekMtpAttacher.attach()` inserts `deepseek_mtp` directly before `lm_head` without altering a single key of the existing `embed`, `prelude`, `core`, `coda`, `final_norm`, or `lm_head` modules. Standalone YAML pairs also live under `configs/models/helion_7b_mtp/` and `configs/training/pretrain/helion_7b_mtp/`.

## Exact Measured Numbers (Meta 7B Audit)

| Metric | Base 7B (`mtp: null`) | Variant A (`chained`, `D=5`) | Variant B (`looped`, `k=2..5`) |
| --- | --- | --- | --- |
| Total unique params | `6,785,048,064` | `7,194,070,784` (`+6.03%`) | **`6,904,628,992`** (**`+1.76%`**) |
| New MTP params | `0` | `409,022,720` | **`119,580,928`** |
| `state_dict` keys | `1,008` | `1,068` (`60` new) | **`1,022`** (**`14` new**) |
| FP8-eligible MTP linears | `0` | `25` | **`5`** |
| Muon8Bit / AdamW new params | `0 / 0` | `408.94M / 78.1K` | **`119.54M / 43.3K`** |
| Horizons predicted | `t+1` | `t+1..t+6` | `t+1..t+5` |
| MTP block passes per step | `0` | `5` (`FFN = 4096`) | **`14`** (`2+3+4+5`, `FFN = 8192`) |

*(Both variants report `mtp/loss_ce`, `mtp/perplexity`, `mtp/bits_per_byte`, `mtp/loss_ratio`, `mtp/offset_loss/<n>`, and `mtp/offset_perplexity/<n>` every 25 steps via `MtpQualityMetric` with zero extra host syncs in `_micro_step`.)*

## Honest Limits

- **More FLOPs than Variant A:** despite using **`3.4×` fewer new parameters** (`119.6M` vs `409.0M`), Variant B executes **`14` full-width `FFN = 8192` block passes** (`2+3+4+5`) per forward/backward step (checkpointed per offset via `use_reentrant=False`). Expect compute cost comparable to adding ~14 trunk layers when `k = 1`, or ~10% extra on `k = 4` trunk passes.
- **No full 7B GPU quality ablation yet:** whether deeper recurrent passes (`k = 2..5`) beat `5` separate compact blocks (`D = 5`) on validation **PPL** (Perplexity) and speculative-decoding acceptance rate remains an open GPU experiment.
- **Checkpoints must resume cleanly after warmup:** `cli/train.py` now checks whether a pulled HF checkpoint already contains all model keys (`_should_resume_hf_checkpoint`) so a restarted pod resumes Phase 2 training instead of restarting Phase 1 warmup.
