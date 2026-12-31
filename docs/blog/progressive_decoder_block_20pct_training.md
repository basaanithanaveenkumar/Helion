# Atomic Decoder-Block Progressive Layer Training: 10% Active + 10% Equally Sampled = 20%

**Why**
Pretraining a **7-billion-parameter (7B)** looped language model like **Helion 7B Elastic Latent Recurrence (ELR)** on a single **96 GB RTX PRO 6000** keeps **FP32** master weights, **FP32** gradients, **8-bit Muon** optimizer states, and activations in Video RAM (**VRAM**) at the same time — **`71.7 GiB` peak** at `k = 1` loop. Previously, Helion's `ProgressiveLayerScheduler` had three practical flaws on looped transformers: (1) `granularity: "auto"` collapsed the whole model into **3 giant macro stages** (`prelude` 22%, `core` 48%, `coda` 24%), (2) even `granularity: "layer"` did not recurse into nested `ModuleList` groups and sampled only `10%` of *remaining* upper stages instead of `10%` of total blocks, and (3) independent `random.sample()` calls could repeatedly hit some upper blocks while skipping others.

**What**
We upgraded `ProgressiveLayerScheduler` and added `DecoderBlockDiscoverer` to perform **atomic decoder-block progressive training** by default on **both looped and non-looped transformers** (while keeping `progressive_layer_training.enabled: false` by default so existing runs stay untouched). On Helion 7B (`56` unique decoder blocks = `14` prelude + `28` core + `14` coda, `93.9%` of all parameters), every decoder block (`RMSNorm + Self-Attention + RMSNorm + SwiGLU FFN + ELR Modulator`) is kept strictly indivisible. Each stage trains **10% contiguous active blocks (`6` blocks)** plus **10% equally-sampled upper blocks (`6` blocks via a persistent shuffled round-robin bag)** = **`12 / 56` (`21.4%`)** trainable blocks at a time. Measured over **50 sampling buckets × 6 draws = 300 draws** across the 50 upper blocks on Stage 1, every single block was drawn **`min = 6`, `max = 6`, `spread = 0`**, with **100% parameter coverage** on both 7B Dense (`1,008 / 1,008` tensors) and 7B MoE-17E (`2,408 / 2,408` tensors).

![Atomic Decoder-Block Progressive Layer Training architecture diagram showing one indivisible decoder block, 56-block Helion 7B progression across Stages 1, 5, and 10, round-robin shuffled-bag equal sampling, and ~19-22 GiB estimated VRAM savings](assets/progressive_decoder_block_20pct_diagram.jpg)
*Notice how every decoder block (`RMSNorm`, `Self-Attention`, `RMSNorm`, `SwiGLU FFN`, `ELR Modulator`) toggles atomically together, the shared ELR heads stay ON whenever any Core block (`14..41`) is trainable, and the shuffled-bag sampler guarantees uniform frequency (`max - min <= 1`) across every cycle.*

---

## 1. The Idea From Scratch (Tiny Worked Example)

Think of a **10-block** transformer (`Block 0` through `Block 9`). Each block is a single self-contained decoder unit containing its layer norms (**Root Mean Square Normalization / RMSNorm**), attention (**Self-Attention**), feed-forward network (**SwiGLU FFN**), and—for looped core and coda layers—its **ELR Modulator**. We **never** freeze half of a block and train the other half.

With `active_block_fraction: 0.10` and `upper_sample_fraction: 0.10`:
- **Active window (`10%` of 10 = `1` block):** fully trained every step during its stage.
- **Equally-sampled upper pool (`10%` of 10 = `1` block):** rotated from the *not-yet-active* blocks above it using a shuffled deck of cards (a **round-robin shuffled bag**). Every block gets drawn once before the deck reshuffles.
- **Everything else:** frozen (`requires_grad = False`, `param.grad = None`).

| Stage | Frozen (Completed) | Active Window (`10%`) | Equally-Sampled Upper Pool (`10%`) | Trainable Total |
| --- | --- | --- | --- | --- |
| **Stage 1** | none | `Block 0` | `1` card drawn from `{1..9}` | **`2 / 10` (`20%`)** |
| **Stage 2** | `Block 0` | `Block 1` | `1` card drawn from `{2..9}` | **`2 / 10` (`20%`)** |
| **Stage 6** | `Blocks 0..4` | `Block 5` | `1` card drawn from `{6..9}` | **`2 / 10` (`20%`)** |
| **Stage 10** | `Blocks 0..8` | `Block 9` | none left | `1 / 10` (`10%`) |

### Scaling Up to Helion 7B Looped (`56` Unique Decoder Blocks)
- `active_k = round(56 × 0.10) = 6` contiguous decoder blocks (`10` stage windows: `(0, 6), (6, 12), …, (48, 54), (54, 56)`).
- `sample_k = round(56 × 0.10) = 6` equally-sampled upper decoder blocks until fewer than `6` remain.
- **Total trainable:** `6 + 6 = 12 / 56` whole decoder blocks (`21.4%`) during Stages 1–9.
- **Shared ELR conditioning heads** (`loop_conditioner`, `entry_modulation`, `adaptive_delta` = `12,720,640` params) stay **ON** whenever *any* core block (`14..41`) is in the active window or sampled upper set, and freeze automatically otherwise.

---

## 2. How Equal Sampling Works (Zero Skipped Blocks)

Earlier progressive schedulers called `random.sample(upper, k)` independently at every interval. Just like rolling dice, some upper blocks got picked twice as often as others.

`ProgressiveLayerScheduler._draw_equal_upper()` fixes this with a **persistent shuffled bag**:
1. Fill `upper_bag` with one copy of every upper block index and shuffle it.
2. Pop `count` distinct indices without replacement for the current `sample_interval_steps` bucket.
3. If `upper_bag` runs empty mid-draw, refill a fresh full shuffled permutation of all upper indices; any index that collides with one already picked in the *current* draw is saved in `deferred` and pushed back into `upper_bag` afterward so **zero** indices are ever dropped from a cycle.
4. Persist `upper_bag` and the RNG state in `state_dict()` / `load_state_dict()`, so resuming from a checkpoint picks up the exact next card in the deck.

---

## 3. Configuration (Opt-In — Off by Default)

An opt-in 7B FP8 config is provided at `configs/training/pretrain/helion_7b/dense_looped_k1_8_fp8_rtx6000_progressive.yaml`:

```yaml
progressive_layer_training:
  enabled: true                  # Default in ProgressiveLayerConfig is false
  granularity: auto              # Resolves to atomic decoder_block on looped & non-looped LMs
  steps_per_stage: 10000
  active_block_fraction: 0.10    # 1st 10% -> 6 contiguous whole decoder blocks on 7B
  upper_sample_fraction: 0.10    # 2nd 10% -> 6 equally-sampled upper blocks (12/56 trainable)
  sample_interval_steps: 100
  min_upper_sampled: 1
  freeze_embeddings: false
  freeze_head: false
  seed: 42
```

Use `active_blocks: 1` and `sampled_upper_blocks: 1` if you want exact integer counts instead of fractions, or set `granularity: macro` to keep the legacy 3-stage `prelude / core / coda` schedule.

---

## 4. Measured Checks & Honest 7B VRAM Estimate

| Check | Measured Result |
| --- | --- |
| 7B Dense Looped (`dense_looped_k1_8.yaml`) discovery | **`56` atomic decoder blocks (`14` + `28` + `14`), `1,008 / 1,008` tensors covered** |
| 7B MoE-17E Looped (`moe_e17_looped_k1_8.yaml`) discovery | **`56` atomic decoder blocks (`14` + `28` + `14`), `2,408 / 2,408` tensors covered** |
| Shared ELR runner heads (`loop_conditioner` + `entry_modulation` + `adaptive_delta`) | `12,720,640` params (coupled to `core_indices = 14..41`) |
| Equal sampling (`50` buckets × `6` draws = `300` draws over `50` upper blocks) | **`min = 6`, `max = 6`, `spread = 0`** |
| Stage 1 trainable block count (7B) | `12 / 56` (`21.4%` — `6` active + `6` sampled) |

### Estimated VRAM Savings on 1× RTX PRO 6000 (96 GB, `k = 1`, `muon_8bit`)

| Memory Bucket | Full (56 / 56 trainable) | Progressive (12 / 56 trainable) | Savings |
| --- | ---: | ---: | ---: |
| FP32 master weights | `25.3 GiB` | `25.3 GiB` | `0 GiB` (forward still runs all blocks) |
| **FP32 gradients (`param.grad`)** | **`25.3 GiB`** | **`~6.5 GiB`** | **`~18.8 GiB`** |
| `Muon8Bit` optimizer states | `~7.0 GiB` | `~7.0 GiB` (lazy; no auto-eviction yet) | `0 GiB` |
| Activations (`k = 1`, `ckpt = 4`) | `~14.0 GiB` | `~11–14 GiB` | `~0–3 GiB` |
| **Estimated Peak VRAM (`k = 1`)** | **`~71.7 GiB`** | **`~50–53 GiB`** | **`~19–22 GiB (~27–30%)`** |

**Honest limits & open items:**
- **No multi-day 7B loss curve yet:** Progressive training is opt-in (`enabled: false` by default). Final validation perplexity vs. full-model training at matched wall-clock time on 7B has not been measured yet.
- **Optimizer states are not evicted when blocks freeze:** `Muon8Bit` allocates state tensors lazily on first update; once an upper block has been sampled once, its `~0.12 GiB` int8 state remains allocated even after freezing later.
- **Input activations still require backward `dX`:** Because `embed` stays trainable by default, autograd still computes `dX` (but skips weight-gradient `dW` GEMMs) through frozen blocks.
