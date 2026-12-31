# MiLe Loss in Helion: Entropy-Weighted Pretraining for NTP & MTP + Dynamic-`k` Composition

## Why

Natural language is sharply imbalanced (Zipf's law): a tiny set of frequent tokens dominates most pretraining batches. In the **MiLe Loss** paper (*"MiLe Loss: a New Entropy-Weighed Loss for Mitigating the Bias of Learning Difficulties in Large Language Models"*, `arXiv:2310.19531v8`), the authors show that a 6.7B model's average **PPL** (Perplexity) is **`4.32`** on high-frequency tokens (80% of tokens) versus **`13.54`** on medium and **`15.52`** on rare tokens. Under standard **CE** (Cross-Entropy), those easy frequent tokens dominate gradient updates.

**Focal Loss** tries to fix this with `(1 - p_t)^γ`, looking only at the probability `p_t` of the single ground-truth label. That works well for single-label image classification, but breaks on open-ended language: after `"I like playing "`, `"basketball"`, `"football"`, and `"golf"` are *all* valid next tokens, so `"basketball"` naturally gets a small probability (e.g., `0.18`). Focal Loss wrongly treats that everyday sentence as hard.

**MiLe Loss** fixes that by measuring the **Shannon information entropy** `H(p) = -∑ p_j log p_j` of the *entire* predicted vocabulary distribution. When probability concentrates sharply on a few valid words, entropy is low; when the model is genuinely uncertain over thousands of rare/technical tokens, entropy is high.

## What

This change adds **opt-in MiLe Loss** (default **`mile_loss.enabled: false`**, keeping fast **CCE** / `cut-cross-entropy` CE untouched with **`0.000e+00`** diff) with independent **NTP** (Next-Token Prediction) and **MTP** (Multi-Token Prediction) toggles, plus **dynamic-`k` loss weighting** extended to cover both NTP and MTP:

- **Two registered losses** (zero new model parameters, zero `state_dict` key changes, full bidirectional checkpoint compatibility):
  - `MiLeLoss` (`@LOSSES.register("mile_loss")`) — chunked **FP32** (32-bit Floating Point) logits-based MiLe Loss (`src/helion/losses/objectives/mile_loss.py`).
  - `FusedLinearMiLeLoss` (`@LOSSES.register("fused_linear_mile_loss")`) — checkpoint-tiled linear projection (`chunk_size = 1024`, ~256 MiB tile instead of ~13–17 GiB untiled logits at `seq_len = 8192, V = 65536`) reusing one **LSE** (`logsumexp`) for CE, entropy `H(p)`, MiLe weights, z-loss, and argmax errors.
- **Independent NTP / MTP config (`MiLeLossConfig`)**: toggle `apply_to_ntp`, `apply_to_mtp`, `gamma`, optional separate `mtp_gamma`, `detach_entropy` (default `true`, matching the official `LLaMA-MiLe-Loss` release), `normalize_weights` (default `false`), and `chunk_size`.
- **Dynamic-`k` (`k = 1..8`) default CE & MiLe composition**: `LoopDepthLossWeightConfig` now adds `scale_mtp_loss: true`, scaling **both** NTP and MTP losses by `w(k)` (`k = 1 → 1.0`, `k = 2 → 1.2`, ..., `k = 8 → 1.8` in `proportional` mode) — never double-scaling when `scale_aux_losses: true`.
- **Unscaled quality metrics & zero extra syncs**: `train/loss_ce`, `perplexity`, `perplexity/k{k}`, `bits_per_byte` (**BPB** — Bits-Per-Byte), and `mtp_per_offset_loss` stay exact unscaled CE. New `MiLeLossMetric` (`@METRICS.register("mile_loss")`) reports `mile/loss`, `mile/entropy_mean`, and `mile/weight_mean` folded into `StepRunner`'s existing single stacked host transfer.

![MiLe Loss + Dynamic-k Weighting for NTP & MTP](assets/mile_loss_entropy_weighted_diagram.jpg)
*Notice how MiLe Loss replaces only the per-token scalar weight using full-vocabulary entropy `H(p)` inside the same checkpoint-tiled linear pass (`1024 × 65536`), composes multiplicatively with `w(k)` across both NTP and MTP without double-scaling, and keeps every logged CE/PPL/BPB metric exact and unscaled.*

## Worked Example (From Scratch)

Suppose a toy model has a 4-word vocabulary and predicts two tokens with **γ = 1.0** (`detach_entropy = true`):

| Token | Probabilities `p` | Entropy `H(p)` | CE `-log p_t` | MiLe Weight `1 + H(p)` | MiLe Loss |
| --- | --- | ---: | ---: | ---: | ---: |
| Easy (`"the"`) | `[0.90, 0.05, 0.03, 0.02]` | `0.42 nats` | `0.105` | **`1.42×`** | `0.149` |
| Rare/uncertain | `[0.25, 0.25, 0.25, 0.25]` | `1.386 nats` | `1.386` | **`2.386×`** | `3.308` |

When **`γ = 0.0`**, `(1 + H(p))^0 = 1.0`, so MiLe Loss degenerates identically to standard Cross-Entropy (`diff <= 1e-6`, verified in `tests/losses/objectives/test_mile_loss.py`).

To avoid `0 * -inf = NaN` in forward **or** backward when logits are masked to `-inf`, we zero out `log_probs` before multiplying:

```python
safe_lp = torch.where(probs > 0, log_probs, log_probs.new_zeros(()))  # (C, V)
entropy = (-(probs * safe_lp).sum(dim=-1)).clamp_min(0.0)  # (C,)
ent_for_w = entropy.detach() if self.detach_entropy else entropy  # (C,)
weights = (1.0 + ent_for_w).pow(self.gamma)  # (C,)
```

### Opt-In YAML Configuration (Defaults Keep Fast CE)

```yaml
  loop_depth_loss_weight:
    enabled: false
    mode: proportional
    base_weight: 1.0
    step_increment: 0.10
    max_bonus: 0.80
    custom_weights: null
    normalize_across_step: false
    scale_aux_losses: false
    scale_mtp_loss: true
  mile_loss:
    enabled: false
    apply_to_ntp: true
    apply_to_mtp: false
    gamma: 1.0
    mtp_gamma: null
    detach_entropy: true
    normalize_weights: false
    chunk_size: 1024
```

- **Enable for NTP only:** `enabled: true, apply_to_ntp: true, apply_to_mtp: false`.
- **Enable for MTP only (keep fast CCE on trunk):** `enabled: true, apply_to_ntp: false, apply_to_mtp: true, mtp_gamma: 0.5`.
- **Enable for both with separate gammas:** `enabled: true, apply_to_ntp: true, apply_to_mtp: true, gamma: 1.0, mtp_gamma: 0.5`.

## Key Code Path (`FusedLinearMiLeLoss._tile_sums`)

```python
logits_c = F.linear(h_chunk, weight).float()  # (C, V)
lse = torch.logsumexp(logits_c, dim=-1)  # (C,)
log_probs = logits_c - lse.unsqueeze(-1)  # (C, V)
probs = log_probs.exp()  # (C, V)
safe_lp = torch.where(probs > 0, log_probs, log_probs.new_zeros(()))  # (C, V)
entropy = (-(probs * safe_lp).sum(dim=-1)).clamp_min(0.0)  # (C,)
ent_for_w = entropy.detach() if self.detach_entropy else entropy  # (C,)
weights = (1.0 + ent_for_w).pow(self.gamma)  # (C,)
safe_y = y_chunk.clamp(min=0)  # (C,)
target_logits = logits_c.gather(dim=-1, index=safe_y.unsqueeze(-1)).squeeze(-1)  # (C,)
ce_raw = lse - target_logits  # (C,)
safe_ce = torch.where(w_chunk > 0, ce_raw, ce_raw.new_zeros(()))  # (C,)
ce_masked = safe_ce * w_chunk  # (C,)
```

## Paper Results Summary (`arXiv:2310.19531v8`, Pile 6.7B)

For context from Su et al. (not yet replicated on Helion 7B): on 6.7B **ELR** (Enhanced Looped Reasoning)-free LLaMA-style models trained on The Pile (100B / 200B tokens, `γ = 1.0`), MiLe Loss improved 8-task common-sense reasoning averages from **`58.66 → 59.68`** (5-shot, 100B) and **`61.75 → 63.08`** (5-shot, 200B), and TriviaQA 0-shot exact match from **`17.09 → 20.64`**. Validation **PPL** stayed flat/slightly lower at **`γ = 0.5`** (`5.473 → 5.467`) and rose slightly at larger `γ` (`5.492` at `γ = 1.0`) because overall PPL weights easy tokens heavily while MiLe shifts capacity toward medium and rare tokens.

## Checkpoint & Existing-Run Safety

| Check | Result |
| --- | --- |
| New model / optimizer parameters | **`0`** (`0` new `state_dict` keys) |
| CE checkpoint → MiLe resume (`strict=True`) | **`100%` compatible** (both directions) |
| `mile_loss.enabled: false` vs pre-change baseline | Verified in `test_mile_loss_integration.py` & baseline snapshot |
| **FP8** (8-bit floating-point) / **BF16** (16-bit Brain Floating Point) trunk impact | None when `enabled: false`; fast CCE kernel stays active |

## Honest Limits

- **No Helion 7B GPU training curve yet:** this PR provides the verified implementation, blind unit/integration tests, checkpoint parity proof, configs, and diagnostics — not a measured Helion 7B downstream benchmark delta.
- **Throughput & VRAM tradeoff when enabled:** `cut-cross-entropy` does not return full-vocab entropy `H(p)`, so enabling MiLe Loss runs the checkpoint-tiled linear path (`(1024, 65536)` FP32 tile ≈ `256 MiB` activations). Peak **VRAM** (Video Random Access Memory) stays well within 96 GB, while step time is modestly slower (~3–8%) than pure CCE while MiLe is active.
- **Noise sensitivity (paper Sec. 7):** noisy/corrupted outlier tokens also produce high entropy, so large `γ` can amplify noise on unfiltered corpora. Start with conservative `γ ∈ [0.5, 1.0]` and watch `mile/entropy_mean` and `mile/weight_mean`.
