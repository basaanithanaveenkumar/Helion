# Variant D: ELR-Conditioned Looped MoE DeepSeek-V3 MTP (`elr_looped_moe`, Preset A)

> [!NOTE]
> **Implementation verified on CPU & meta-device 7B audit.** Variant D (`elr_looped_moe`, Preset A), fresh-pod Stage 1 → Stage 2 continuation (`StageInitLoader`), post-summary checkpoint weight-match logging (`ModelSummaryLogger.log_checkpoint_match`), 7B YAML configs, and `scripts/fp8_7B_looped_mtp_elr_moe_continue.sh` are implemented and verified with unit, integration, and held-out tests (`ruff` clean, `1,560 passed, 17 deselected` visible CPU suite with `CUDA_VISIBLE_DEVICES=""`, `5/5` checkpoint-match logging tests, and `4/4` held-out tests including exact Section 8 parity). Live RTX PRO 6000 GPU training curves remain open.

## Why

[Variant C1 (`elr_looped`, default MTP)](deepseek_mtp_elr_conditioned_7b.md) keeps parameter overhead small (`+248.9M`, `+3.67%`), but its shared 2-layer block uses a **dense `8192`-wide SwiGLU FFN** (Feed-Forward Network) executed **`28` times** per microbatch (`2` layers × `[2, 3, 4, 5]` loops across `t+2..t+5`). On a single **96 GB RTX PRO 6000 Blackwell** running mixed-depth trunk loops (`k = [1, 2, 4, 6, 8]`), those `28` dense `8192` passes add substantial compute (**FLOPs** — Floating-Point Operations).

At the same time, reusing one shared stage for four different prediction horizons (`t+2`, `t+3`, `t+4`, `t+5`) asks a single set of weights to solve both short-range syntax prediction and longer-range planning. A plain additive `offset_embed[n]` bias after `2D → D` fusion does not tell the **ELR** (Enhanced Looped Reasoning) conditioner or an expert router *which* future offset it is currently refining.

## What

**Variant D (`elr_looped_moe`, Preset A)** combines two upgrades inside Helion's opt-in **MTP** (Multi-Token Prediction) head while leaving the `6,785,048,064`-parameter 7B trunk untouched (`1,008 / 1,008` keys preserved):

- **SOTA concat offset fusion (`2D + 512 → D`):** encodes `offset / num_offsets` with a sinusoidal **MLP** (Multi-Layer Perceptron) + **RMSNorm** (Root Mean Square Normalization) (`d_off = 512`, `460,288` params), concatenates it with normalized `prev_hidden` and `shifted_embed` (`6656 → 3072`, **MXFP8**-aligned since `6656 = 52 × 128`), and feeds a zero-initialized `cond_proj` (`512 → 256`) directly into `LoopConditioner`.
- **Sparse `DeepSeekMoE` FFN inside the shared 2-layer stage (`1` shared + `8` routed, `top_k = 2`, `expert_hidden_dim = 1024`):** replaces the dense `8192` FFN with a **MoE** (Mixture of Experts) block using sigmoid routing and auxiliary-loss-free bias balancing. Active FFN params drop from **`75,497,472`** to **`28,336,128`** per layer (**`2.66×` fewer active FFN params/FLOPs per pass** across all `28` passes) while total FFN capacity *grows* by **`+12.5%`** (`9 × 1024 = 9216` vs `8192`).
- **Measured meta-device analytical cost (Preset A):** `6,785,048,064` → **`7,054,939,136`** params (**`+269,891,072` / `+3.98%`**), **`117`** new `state_dict` keys (`1,125` total), **`59` FP8** (8-bit floating-point) linears + **`36` BF16** (16-bit Brain Floating Point) / **FP32** (32-bit Floating Point)-kept linears, **`34`** `torch.compile` leaves.
- **Stage 2 continuation context:** designed for resuming the 3.5K-step `helion_7b_dense_looped_k1_8_fp8_rtx6000` checkpoint with **`new_param_warmup_steps: 500`** (trunk frozen for steps `1..500`), mixed trunk depths (`ensure_these_k_everystep: [1]`, `mixed_depth_loop_choices: [2, 4, 6, 8]`, no `k=1` warmup), dynamic-`k` **CE** (Cross-Entropy) loss weighting (`scale_mtp_loss: true`), and fresh-pod rolling dataloader resume.

![Variant D: ELR-Conditioned Looped MoE DeepSeek-V3 MTP](assets/deepseek_mtp_elr_looped_moe_diagram.jpg)
*Notice the two-step flow: Step 1 (left) concatenates normalized `prev_hidden`, `shifted_embed`, and the sinusoidal+MLP `offset_embed` once per offset (`6656 → 3072`), while sending a dashed zero-initialized `cond_proj` (`512 → 256`) into Step 2 (center). Inside Step 2's loop, `28` layer passes reuse one shared `2L` **GQA** (Grouped-Query Attention) + `DeepSeekMoE` block whose active FFN width is `3072` (`2.66×` smaller than `8192`).*

![Helion ELR + Looped MoE MTP Impact Showcase](assets/helion_impact_elr_mtp_moe.mp4)
*Silent 30s showcase (1920×1080 @ 60fps): 2.0s kinetic intro + 26.0s measurable Stage 2 impact (`56 → 252` effective layers, `loss_ce 4.32 → 3.09`, `mtp/loss_ce 11.35 → 3.74`, MoE `entropy_norm = 0.9998`, `0` dead experts).*

![Helion ELR + Looped MoE MTP Bar Comparison](assets/helion_impact_elr_mtp_moe_bars.gif)
*Looping standalone bar comparison (1280×720 @ 30fps, white-and-crimson editorial standard).*

## A Tiny Worked Example (`t+2` vs `t+5`)

Think of predicting future tokens like drafting a sentence at two different distances ahead:

Suppose the trunk reads `["The", "cat", "sat"]` and outputs `h_3` (which predicts `"on"` at `t+1` via the untouched `lm_head`). Now `elr_looped_moe` predicts `t+2` (`"the"`) and `t+5` (`"mat"`) using the **same** 2-layer block:

1. **Offset `t+2` (`stage_idx = 0`, `k = 2`):**
   - **Step 1 (once):** `offset_embed(0)` encodes `1 / 4 = 0.25` into `o_norm (512)`. Concatenates `[RMSNorm(h_3), RMSNorm(Emb("on")), o_norm]` → `(6656)` → `Linear(6656 → 3072)` → `base`.
   - **Step 2 (`i = 1, 2`):** `c_i = loop_conditioner(i, 2) + cond_proj(o_norm)`. `EntryModulation` scales `s + base`, each of the 2 layers runs causal **GQA** (`24` query heads, `8` key/value heads) + `DeepSeekMoE` (`1` shared + top-`2` of `8` routed experts, active width `3072`) modulated by **AdaLN** (Adaptive Layer Normalization) adapters `attn_cond` / `ffn_cond` (`rank = 256`), and `AdaptiveDeltaUpdate` updates `state`.
   - **Step 3:** `out_norm(state)` scores `"the"` via `FusedMtpLoss` against the shared `lm_head.weight` and becomes `prev_hidden` for `t+3`.
2. **Offset `t+5` (`stage_idx = 3`, `k = 5`):**
   - **Step 1 (once):** `offset_embed(3)` encodes `4 / 4 = 1.00`, building a distinct `base` and `offset_cond`.
   - **Step 2 (`i = 1..5`):** runs `5` refinement passes (`10` layer passes) instead of `2`. Because `c_i` carries both loop progress `(i/5, 5/5)` and `offset_cond`, the AdaLN adapters and `DeepSeekMoE` router can specialize experts differently for long-range `t+5` planning versus short-range `t+2` grammar.

## Step-by-Step Pseudocode

```python
# Step 1 (once per offset, NOT repeated inside the ELR loop):
h_norm = self.hidden_norm(prev_hidden)                     # (B, T, 3072)
e_norm = self.embed_norm(shifted_token_embeddings)         # (B, T, 3072)
o_norm = self.offset_embed.encode(stage_idx, num_offsets)  # (1, 1, 512) -> expanded (B, T, 512)
fused  = torch.cat([h_norm, e_norm, o_norm], dim=-1)       # (B, T, 6656) -- 52 * 128 MXFP8-aligned
base   = self.proj(fused)                                  # (B, T, 3072)
o_cond = self.offset_embed.cond_proj(o_norm[:1, :1, :])    # (1, 1, 256), zero-initialized

# Step 2 (ELR recurrence loop, k = loop_counts[stage_idx], e.g. [2, 3, 4, 5]):
state = base                                               # (B, T, 3072)
for loop_idx in range(1, num_loops + 1):
    c_i       = self.loop_conditioner(loop_idx, num_loops) + o_cond        # (1, 1, 256)
    s_tilde   = state + base                                               # (B, T, 3072)
    z_i       = self.entry_modulation(s_tilde, base, c_i, loop_idx=loop_idx)
    candidate = self.apply_block(z_i, cond=c_i)            # 2L GQA + DeepSeekMoE (1S+8R, top-2)
    state     = self.adaptive_delta(state, candidate, s_tilde, c_i, loop_idx=loop_idx)

# Step 3 (normalize, score via shared lm_head.weight, chain to next offset):
out = self.out_norm(state)                                 # (B, T, 3072)
```

Notice that `LoopConditioner`, `EntryModulation`, `LoopConditionedSublayer` (`attn_cond` / `ffn_cond`), and `AdaptiveDeltaUpdate` live **solely inside `deepseek_mtp`** and run only during Step 2 — they never touch your trunk's existing `core.*` or `coda.*` weights.

## Does the Offset Embedding Really Matter? (Add vs. Concat + ELR/MoE Conditioning)

The honest linear-algebra answer is subtle:

- **Pure linear concat alone is equivalent to addition in expectation.** Because `W @ [h; e; o] = W_h h + W_e e + W_o o`, concatenating `o_n` into `Linear(6656 → 3072)` without anything else can still only shift `base` by a token-independent vector — mathematically the same representational class as `anchor + offset_embed[n]`.
- **Two practical reasons concat still wins over bare add:**
  1. **Clean gradient decoupling under `Muon8Bit` & `MXFP8`:** normalizing `o_n` with `RMSNorm(512)` and keeping `6656 = 52 × 128` aligns the projection nicely for Blackwell **MXFP8** while separating the `offset_embed` scale from `h` and `e`.
  2. **It matters *substantially* once paired with `cond_proj` → `LoopConditioner` (nonlinear modulation):** adding zero-initialized `cond_proj(o_norm)` to `c_i` feeds horizon identity directly into `EntryModulation`, `attn_cond`, `ffn_cond`, and indirectly into `DeepSeekMoE`'s token routing. Without it, a single shared block only guesses the offset from the shifted token embedding and loop count `k` (which breaks down if you ever evaluate with different inference `loop_counts`, e.g. changing `t+2..t+5` from `[2,3,4,5]` to `[1,1,1,1]` for fast speculative drafting).
- **The cost is negligible:** `offset_embed` (`460,288` params) + the widened `6656 → 3072` slice (`+1,572,864` params) totals just **`2,033,152` params (`0.03%` of 7B)**. Because `cond_proj` is zero-initialized and `skip_module_patterns` already includes `"embed"`, step-0 output parity stays clean and all offset parameters stay in **BF16**/**FP32** with AdamW.

## Exact Meta-Device Analytical Audit (Preset A vs Existing 7B Variants)

| Metric | Base (`mtp: null`) | A: `chained` | B: `looped` | C1: `elr_looped` | **D: `elr_looped_moe` (Preset A)** |
| --- | ---: | ---: | ---: | ---: | ---: |
| Total params | `6,785,048,064` | `7,382,814,464` | `7,005,298,688` | `7,033,994,752` | **`7,054,939,136`** |
| New MTP params | `0` | `+597,766,400` | `+220,250,624` | `+248,946,688` | **`+269,891,072`** |
| Overhead vs 7B | `0.00%` | `+8.81%` | `+3.25%` | `+3.67%` | **`+3.98%`** |
| Keys (`1,008` base + new) | `1,008` | `1,068` (`+60`) | `1,030` (`+22`) | `1,064` (`+56`) | **`1,125` (`+117`)** |
| Shared stage × layers | `0` | `5 × 1L` | `1 × 2L` | `1 × 2L` | **`1 × 2L`** |
| Layer passes (`k`) | `0` | `5` (`[1,1,1,1,1]`) | `28` (`[2,3,4,5]`) | `28` (`[2,3,4,5]`) | **`28` (`[2,3,4,5]`)** |
| FFN capacity / layer | — | `8192` dense (`75.5M`) | `8192` dense (`75.5M`) | `8192` dense (`75.5M`) | **`9216` MoE (`85.0M`, `+12.5%`)** |
| Active FFN / layer pass | — | `8192` (`75.5M`) | `8192` (`75.5M`) | `8192` (`75.5M`) | **`3072` (`28.3M`, `2.66×` lower)** |
| FP8 / BF16-kept linears | `0 / 0` | `25 / 0` | `9 / 0` | `9 / 31` | **`59 / 36`** |
| Muon8Bit new params | `0` | `597,688,320` | `220,200,960` | `220,200,960` | **`240,648,192`** |
| AdamW new params | `0` | `78,080` | `49,664` | `28,745,728` | **`29,242,880`** |
| `torch.compile` leaves | `0` | `35` | `11` | `17` | **`34`** |

*(Component breakdown inside Variant D: `offset_embed` = `460,288`; `proj (6656 → 3072)` = `20,447,232` vs `18,874,368` for `2D → D` (`+1,572,864`); `DeepSeekMoE` per layer = `84,959,232` total / `28,336,128` active vs `75,497,472` dense `8192`.)*

## Planned Stage 2 Configuration Snippet

```yaml
training:
  # Mixed trunk depth immediately (no k=1 warmup) + dynamic-k CE weighting:
  use_mixed_depth_loops: true
  mixed_depth_mode: warmup_then_sample
  mixed_depth_warmup_fraction: 0.0
  mixed_depth_warmup_steps: 0
  mixed_depth_loop_choices: [2, 4, 6, 8]
  ensure_these_k_everystep: [1]
  loop_depth_loss_weight:
    enabled: true
    mode: proportional
    base_weight: 1.0
    step_increment: 0.10
    normalize_across_step: false
    scale_aux_losses: false
    scale_mtp_loss: true
  # Variant D (Preset A): ELR-conditioned looped MoE MTP head:
  mtp:
    variant: elr_looped_moe
    num_offsets: 4
    num_layers_per_stage: 2
    loop_counts: [2, 3, 4, 5]
    offset_dim: 512
    num_routed_experts: 8
    num_shared_experts: 1
    top_k: 2
    expert_hidden_dim: 1024
    loss_coeff: 0.3
    d_cond: 256
    low_rank: 256
    entry_shift: true
    loop1_scale: 1.0
  # Freeze all 1,008 trunk keys for the first 500 optimizer steps:
  new_param_warmup_steps: 500
```

## Stage 2 Launch Script & Fresh-Pod Continuation

Launch on a fresh 1× RTX PRO 6000 Blackwell pod (96 GB, MXFP8) with:

```bash
HF_TOKEN=<your_hf_token> ./scripts/fp8_7B_looped_mtp_elr_moe_continue.sh
```

What happens automatically:

1. **Pulls Stage 1 seed without touching Stage 1 on HF:** `StageInitLoader` downloads only `latest.pt` and `dataloader_state.json` (never `tb/**`) from `helion_7b_dense_looped_k1_8_fp8_rtx6000` into `<output_dir>/_init_source/`, keeping your 3.5K-step Stage 1 folder untouched. Stage 2 saves and pushes to its own subfolder `helion_7b_dense_looped_k1_8_fp8_rtx6000_mtp_elr_looped_moe`.
2. **Resumes rolling data without repeating earlier tokens:** seeds `interleave_state.json` before `RollingProducer` starts on an empty cache dir, and rebases local `step = 0` cleanly to eliminate any shard-flush race condition.
3. **500-step frozen-trunk warmup → full all-layer training:** matches all `1,008 / 1,008` trunk keys, freezes them for optimizer steps `1..500` so the `117` new `elr_looped_moe` tensors adapt first, then unfreezes all layers from step `501+`.
4. **Next-5-token prediction:** `lm_head` predicts `t+1` and `elr_looped_moe` (`num_offsets: 4`, `loop_counts: [2, 3, 4, 5]`) predicts `t+2..t+5` via `FusedMtpLoss`.

## Honest Limits

- **Not yet GPU-benchmarked:** every parameter count, key count, FP8/Muon routing split, and compile-leaf count above is verified on the real implementation via meta-device 7B audit (`yaml == attached`), and behavior is verified on CPU unit, integration, and held-out tests. Live RTX PRO 6000 `tok/s`, **PPL** (Perplexity), **BPB** (Bits-Per-Byte), `mtp/offset_loss/<n>`, and speculative-decoding acceptance remain open benchmarks.
- **Unfused Python expert dispatch inside `DeepSeekMoE`:** Helion's current `DeepSeekMoE` uses an `index_select`/`index_add` Python loop over separate `gate`, `up`, and `down` expert linears (`use_fused_projections=False`). That is clean and fast for `8` routed experts (`59` FP8 linears), though not yet a grouped-GEMM kernel.
- **Attention FLOPs stay at `28` full GQA passes:** MoE shrinks the **FFN** FLOPs by **`2.66×`**, not the causal self-attention passes across `seq_len = 8192`.
- **Step-0 zero-init gating:** just like `elr_looped`, `cond_proj`, `EntryModulation`, `LoopConditionedSublayer`, and `AdaptiveDeltaUpdate` start at zero for step-0 stability, so `offset_embed.net` and `loop_conditioner` receive `0.0` gradients specifically on step `0` until the first optimizer update moves the gates off zero.
- **Open ablations:** router load balance across `t+2..t+5`, `cond_proj` on vs. off, and free per-loop routing vs. cross-loop `route_replay` inside the MTP stage all need GPU validation once implemented.
