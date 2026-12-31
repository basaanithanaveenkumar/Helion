# Variant A: Unrolled Chained DeepSeek-V3 MTP on Helion 7B (1L/Stage, `FFN = 8192`, `t+2..t+6`)

## Why

Standard next-token pretraining gives a language model only **one** training signal per position: given tokens `t_1..t_i`, predict `t_{i+1}`. DeepSeek-V3 showed that predicting multiple future tokens sequentially — feeding each stage's hidden state together with the next ground-truth token's embedding — gives denser gradient supervision across the trunk and yields ready-made draft heads for speculative decoding.

Our legacy `src/helion/nn/blocks/heads/mtp_head.py` uses Meta/Gloeckle-style *parallel linear projections* (`D -> D -> V`), which materialize full `(B, T, 65536)` logits (~2 GiB per offset at `seq_len = 8192`). On a single **96 GB RTX PRO 6000 Blackwell** (`SM120`), we wanted true **DeepSeek-V3 sequential Transformer MTP** (Multi-Token Prediction) — **without** touching the base 7B **ELR** (Enhanced Looped Reasoning) trunk, **without** breaking any existing `1,008`-key checkpoint, and **without** training from scratch.

## What

This post covers **Variant A — Unrolled Chained MTP** (opt-in via `mtp.variant: chained`, with base `TrainConfig.mtp` defaulting to **`null`** so existing runs stay bit-exact):

- **5 sequential full-width MTP stages (`D = 5`, `num_layers_per_stage = 1`, `ffn_hidden_dim = 8192`)** matching every trunk layer's **FFN** (Feed-Forward Network) width and predicting `t+2, t+3, t+4, t+5, t+6` alongside the untouched main `lm_head` (`t+1`).
- **Measured 7B parameter cost:** `6,785,048,064` → **`7,382,814,464`** params (**`+597,766,400` / `+8.81%`**), adding **`25`** **FP8** (8-bit floating-point)-eligible linear layers (`597,688,320` Muon8Bit params + `78,080` AdamW norm params) and **`35`** `torch.compile` leaf modules.
- **100% old checkpoint preservation:** `PartialCheckpointLoader` matches **`1,008 / 1,008`** base keys (`0` shape mismatches, `0` unexpected, **`60`** fresh MTP keys).
- **Zero materialized `(B, T, V)` logits:** `FusedMtpLoss` scores every offset directly against the shared `lm_head.weight` through `FusedLinearCrossEntropy`.
- **Two-phase continuation:** Phase 1 freezes all `1,008` trunk keys (`new_param_warmup_steps: 1000`) to warm up the `60` new MTP tensors first; Phase 2 unfreezes and trains the full 7.38B model jointly.

![Variant A: Unrolled Chained MTP (D = 5, 1L/Stage, FFN = 8192)](assets/deepseek_mtp_unrolled_chained_diagram.jpg)
*Notice how each MTP stage takes both the previous stage's hidden state and the shifted token embedding, passes through a full-width `1`-layer `FFN = 8192` causal Transformer block, and shares the existing `lm_head.weight` via Fused **CE** (Cross-Entropy) — leaving the `1,008`-key base trunk untouched.*

### All 4 Variants Side by Side

![Helion 7B DeepSeek-Style MTP Extensions — All 4 Variants](assets/deepseek_mtp_7b_variants_diagram.jpg)
*Compare Variant A (`+597.8M` params, `5` independent `1`-layer stages) against [Variant B (`looped`, `+220.3M`)](deepseek_mtp_looped_shared_7b.md), [Variant C1 (`elr_looped`, default MTP, `+248.9M`)](deepseek_mtp_elr_conditioned_7b.md), and [Variant C2 (`elr_chained`, `+648.1M`)](deepseek_mtp_elr_conditioned_7b.md).*

## How a Single Stage Works (From Scratch)

For a tiny example at position `i = 3` in a sequence `["The", "cat", "sat", "on", "the", "mat"]`:

1. The untouched 7B trunk reads `["The", "cat", "sat"]` and emits `h_3` to predict `"on"` (`t+1`) via `lm_head`.
2. **MTP 1** (`offset = 2`, `shift = 1`) normalizes `h_3` and the shifted token embedding `Emb("on")` separately using **RMSNorm** (Root Mean Square Normalization), concatenates them into a `2D = 6144` vector, projects back to `D = 3072` with `Linear(2D -> D)`, runs `num_layers_per_stage = 1` causal **GQA** (Grouped-Query Attention) + **SwiGLU** (Swish-Gated Linear Unit, `hidden = 8192`) `DeepSeekMtpLayer`, and outputs `h^(1)_3` to predict `"the"` (`t+2`).
3. **MTP 2** (`offset = 3`, `shift = 2`) consumes `h^(1)_3` and `Emb("the")` to predict `"mat"` (`t+3`), continuing cleanly through **MTP 5** (`t+6`).

To keep static `(B, T, D)` tensor shapes for `torch.compile` and `PortValidator`, `DeepSeekMtpHead` left-shifts `token_embeddings` and pads the tail with `shift` zero vectors:

```python
pad = token_embeddings.new_zeros((batch_size, shift, dim))  # (B, shift, D)
shifted_embed = torch.cat([token_embeddings[:, shift:, :], pad], dim=1)  # (B, T, D)
```

Inside `FusedMtpLoss`, each offset slices off the padded tail (`hidden[:, :T - shift, :]` vs `labels[:, shift:]`) before calling `FusedLinearCrossEntropy`.

## Real Code Highlights

### Fusion + Modular Layer Stack (`DeepSeekMtpStage`)

```python
    def fuse_inputs(self, prev_hidden: Tensor, shifted_embed: Tensor) -> Tensor:
        h_norm = self.hidden_norm(prev_hidden)  # (B, T, D)
        e_norm = self.embed_norm(shifted_embed)  # (B, T, D)
        fused = torch.cat([h_norm, e_norm], dim=-1)  # (B, T, 2D)
        return self.proj(fused)  # (B, T, D)

    def apply_block(self, tokens: Tensor, cond: Tensor | None = None) -> Tensor:
        hidden = tokens  # (B, T, D)
        for layer in self.layers:
            hidden = layer(hidden, cond=cond)  # (B, T, D)
        return hidden  # (B, T, D)
```

### Opt-In Config (`mtp: null` by Default)

Base `configs/training/pretrain/helion_7b/dense_looped_k1_8_fp8_rtx6000.yaml` sets `mtp: null`. To enable Variant A (or launch standalone `configs/training/pretrain/helion_7b_mtp/dense_looped_k1_8_fp8_rtx6000_mtp_chained.yaml`), set:

```yaml
  mtp:
    variant: chained
    num_offsets: 5
    ffn_hidden_dim: 8192
    num_layers_per_stage: 1
    loop_counts: null
    loss_coeff: 0.3
    use_qk_norm: true
    norm_eps: 1.0e-06
    dropout: 0.0
    use_bias: false
    use_fused_projections: true
  new_param_warmup_steps: 1000
```

## Metrics Without Slowing Training

`MtpQualityMetric` (`@METRICS.register("mtp_quality")`) is enabled in `configs/metrics/pretrain.yaml` every 25 steps (`log_console: true`, `log_tensorboard: true`) and runs pure CPU float math on scalars already computed per step:

- `mtp/loss_ce` and `mtp/perplexity` (**PPL** — Perplexity)
- `mtp/bits_per_byte` (**BPB** — Bits-Per-Byte, when `num_bytes > 0`)
- `mtp/loss_ratio` (`mtp/loss_ce / main_loss`)
- `mtp/offset_loss/<n>` and `mtp/offset_perplexity/<n>` for each offset `2..6`

`StepRunner._micro_step` adds **zero** extra host-device syncs; all offset losses are stacked into one tiny host read inside `_merge_micro_records` after `optimizer.step()`. On non-MTP runs (`mtp: null`), `MtpQualityMetric` returns `{}`.

## Exact Measured Numbers (Meta 7B Audit)

| Metric | Base 7B (`mtp: null`) | Variant A (`chained`, `D=5`, `1L`, `FFN=8192`) |
| --- | --- | --- |
| Total unique params | `6,785,048,064` | **`7,382,814,464`** (`+8.81%`) |
| New MTP params | `0` | **`+597,766,400`** |
| `state_dict` keys | `1,008` | `1,068` (`1,008` matched / `60` new) |
| FP8-eligible / BF16-kept linears | `0 / 0` | **`25 / 0`** |
| Muon8Bit / AdamW new params | `0 / 0` | `597,688,320 / 78,080` |
| `torch.compile` leaf modules | `0` | `35` |
| MTP layer passes per step | `0` | `5` (`5 stages × 1 layer × 1 loop`) |

*(Note: YAML-built and `DeepSeekMtpAttacher.attach()`-built models produce identical counts down to the last parameter and key.)*

## Honest Limits

- **No full GPU/7B MTP training curve yet:** this PR delivers the verified implementation, blind unit/integration tests, checkpoint compatibility proof, and configs — not a measured validation-loss gain on a 7B run.
- **Unrolled parameter growth:** full `FFN = 8192` width adds `~119.55M` params per `1`-layer stage (you can still override `ffn_hidden_dim: 4096` in YAML if you want a smaller compact stage). For constant parameter overhead across deeper horizons, see [Variant B: Looped Shared-Block MTP](deepseek_mtp_looped_shared_7b.md) or [Variant C1: ELR-Conditioned Looped MTP](deepseek_mtp_elr_conditioned_7b.md).
- **Single-GPU compute cost:** running 5 extra full-width blocks per step adds forward/backward compute on top of the 7B trunk (`seq_len = 8192`); expect slightly lower `tok/s` than `mtp: null` (exact delta must be benchmarked on the RTX PRO 6000).
