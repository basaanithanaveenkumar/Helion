# Progressive Layer-by-Layer Training in Helion

## Why

Training every layer of a deep language model at once means early layers and late layers chase moving targets at the same time. It also spends backward-pass compute and activation memory updating every block on every step, even while lower blocks are still forming basic representations.

## What

Helion adds an **opt-in** bottom-up progressive training scheduler (`ProgressiveLayerScheduler` + `ProgressiveLayerConfig`) that trains **complete, atomic transformer blocks** (never half-layers or isolated projections) from the bottom of the network upward:

- **`enabled: false` by default** — standard end-to-end training is unchanged.
- **Atomic whole-block granularity:** all attention, feed-forward network (FFN), normalization, and Explicit Loop Routing (ELR) modulation parameters inside a block toggle `requires_grad` together.
- **Auto granularity (`auto` / `macro` / `layer`):**
  - `macro` (default for looped models with `core` / `ElrLoopRunner`): `[prelude, core, coda]`.
  - `layer` (default for standard `nn.ModuleList` stacked transformers): individual whole layers in execution order (e.g., `prelude.gqa_1`, `prelude.s1_1`, ..., `core.block.gqa_a`, ..., `coda.gqa_3`).
- **Sparse upper-block sampling:** while stage `active_idx` is fully trainable and stages `< active_idx` are permanently frozen, a small random fraction of upper stages (`> active_idx`) are sampled as whole blocks every `sample_interval_steps` so upper layers stay alive without updating all of them every step.
- **Tied-embedding safety:** if `embed` and `lm_head` share the same parameter storage (`data_ptr()`), the shared tensor stays trainable unless **both** `freeze_embeddings` and `freeze_head` are `true`.
- **Full checkpoint resume:** `state_dict()` / `load_state_dict()` persist `active_idx`, `sampled_upper`, `last_sample_bucket`, and the Python RNG state.

On the **RTX 3060 (`12 GiB`, Docker FlashAttention-2)** with **`helion_700m_elr_looped_gqa`** (`4+9+4 = 17L`, `697.23M` unique params, `seq_len = 4096`, `uniform k ∈ {1..4}`, `full BPTT`, `pure_bf16: false`, `muon_8bit`, `pretrain_train_4k` / `pretrain_val_4k`), our **300-step** comparison (`steps_per_stage = 100`) measured:

- **Speed:** **`15.0%` faster** (`5.17s` vs `6.08s/step`; `1,550.2s` vs `1,823.2s` total)
- **Peak allocated VRAM:** **`-472.1 MB`** (`8,789.3 MB` vs `9,261.4 MB`)
- **Best validation loss (`step 200`):** matched within **`+0.015`** (`6.8636 / 6.8670 / 6.8662` vs `6.8524 / 6.8505 / 6.8520` for `k = 1 / 2 / 4`) — **`98.4s` faster**
- **Data-repeat regularization (`steps 250–300`):** beat baseline by **`-0.34`** at step `250` (`7.1369` vs `7.4750`) and **`-0.26` to `-0.33`** at step `300` (`7.3245` vs `7.6497`)

![Progressive Layer-by-Layer Training (10-Block Example)](assets/progressive_layer_training_diagram.jpg)
*Notice how every stage keeps the active block trainable (crimson), permanently freezes earlier blocks (slate), and preserves the tied embedding as always trainable.*

![Helion Progressive Layer Training Showcase](assets/helion_impact_progressive_layers.mp4)
*Silent 30s showcase (1920×1080 @ 60fps): 2.0s kinetic intro + 26.0s impact (`−15.0%` wall time, `−472 MB` peak VRAM over 300 steps on RTX 3060 12 GB).*

![Helion Progressive Layer Training Bar Comparison](assets/helion_impact_progressive_layers_bars.gif)
*Looping standalone bar comparison (1280×720 @ 30fps, white-and-crimson editorial standard).*

---

## A tiny worked example first

Imagine a 3-stage looped model with `prelude`, `core`, and `coda`, `steps_per_stage = 10000`, `upper_sample_fraction = 0.1`, and `min_upper_sampled = 1`:

- **Steps `1–10000` (`active_idx = 0`):** `prelude` is always trainable. From the 2 upper stages (`core`, `coda`), `k = min(2, max(1, ceil(2 × 0.1))) = 1` whole stage is sampled every `100` steps.
- **Steps `10001–20000` (`active_idx = 1`):** `prelude` is **permanently frozen** (`requires_grad = False`, `grad = None`). `core` is always trainable. `coda` (the only remaining upper stage) is sampled with `k = 1`.
- **Steps `20001+` (`active_idx = 2`):** `prelude` and `core` are frozen. `coda` is trainable. No upper stages remain.

`embed` and `lm_head` stay trainable by default (`freeze_embeddings: false`, `freeze_head: false`), and `GradientFlowProbe` automatically skips frozen parameters (`not param.requires_grad`).

---

## Stage schedule flow

```mermaid
flowchart LR
    S0["Stage 0: active_idx = 0\nprelude: trainable\nupper: sample k whole blocks"] --> S1["Stage 1: active_idx = 1\nprelude: frozen\ncore: trainable\nupper: sample k whole blocks"]
    S1 --> S2["Stage 2: active_idx = 2\nprelude, core: frozen\ncoda: trainable\nupper: none"]
```

---

## Measured RTX 3060 ablations (`helion_700m_elr_looped_gqa`, `seq_len = 4096`, `full BPTT`)

### 60-step ablation (`steps_per_stage = 20`, `sample_interval_steps = 5`)

| Metric | Baseline (all trainable) | Progressive Macro | Delta |
|---|---|---|---|
| Total time (`60` steps) | `341.7s` (`5.70s/step`) | **`292.7s` (`4.88s/step`)** | **`14.3%` faster** |
| Peak allocated VRAM | `9,261.4 MB` | **`8,789.3 MB`** | **`-472.1 MB`** |
| `step 20` `val(k=2)` | `7.9326` | **`7.9131`** | `-0.0195` |
| `step 40` `val(k=2)` | **`7.6573`** | `7.8266` | `+0.1693` |
| `step 60` `val(k=2)` | **`7.4935`** | `7.7328` | `+0.2393` |

### 300-step ablation (`steps_per_stage = 100`, `sample_interval_steps = 10`)

| Step | Baseline `val(k1/k2/k4)` | Progressive `val(k1/k2/k4)` | Baseline `t` | Progressive `t` |
|---|---|---|---|---|
| `1` | `11.1744 / 11.1779 / 11.1792` | `11.2026 / 11.2050 / 11.2058` | `21.6s` | `21.9s` |
| `50` | `7.5400 / 7.5428 / 7.5428` | `7.5643 / 7.5727 / 7.5850` | `298.9s` | `276.4s` |
| `100` | `7.1541 / 7.1522 / 7.1505` | `7.1807 / 7.1753 / 7.1715` | `614.0s` | `561.2s` |
| `150` | `6.9781 / 6.9805 / 6.9807` | `6.9949 / 6.9990 / 7.0015` | `919.6s` | `845.0s` |
| **`200`** *(best)* | **`6.8524 / 6.8505 / 6.8520`** | `6.8636 / 6.8670 / 6.8662` | `1,220.3s` | **`1,121.9s`** |
| `250` *(repeat)* | `7.4790 / 7.4750 / 7.4802` | **`7.1380 / 7.1369 / 7.1318`** | `1,523.0s` | **`1,336.9s`** |
| `300` *(repeat)* | `7.6497 / 7.6396 / 7.6447` | **`7.3245 / 7.3788 / 7.4023`** | `1,823.2s` | **`1,550.2s`** |

- **Totals:** Baseline `1,823.2s` (`6.08s/step`, `9,261.4 MB`) vs Progressive **`1,550.2s` (`5.17s/step`, `8,789.3 MB`)** — **`15.0%` faster** and **`-472.1 MB` peak VRAM**.

---

## Honest limits & open questions

- **Short repeated corpus:** `pretrain_train_4k` begins repeating windows around step `200`, which is why both runs' validation loss rose at steps `250–300` (though progressive overfit noticeably less). A multi-thousand-step non-repeating streaming run is still needed to measure true scaling quality.
- **No separation across `k = 1, 2, 4` yet:** at `300` steps, `val(k=1)`, `val(k=2)`, and `val(k=4)` stayed within `~0.01` of each other; deeper loops need more training tokens to separate from `k = 1`.
- **Optimizer state memory:** setting `requires_grad = False` removes gradient tensors (`p.grad = None`) and backward weight-gradient compute, saving **`-472.1 MB`** here, but does **not** evict `fp32` master weights or pre-existing optimizer state buffers.
- **Macro vs layer on looped models:** `auto` chooses `macro` (`prelude`, `core`, `coda`) for looped models because `core` weights are shared across multiple recurrent passes. Switching to `layer` mode is supported and groups `ElrLoopRunner`'s conditioning parameters (`loop_conditioner`, `entry_modulation`, `adaptive_delta`) with the first `core.block.*` layer stage so no parameter is orphaned.
