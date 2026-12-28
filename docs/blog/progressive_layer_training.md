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

No full training run using `progressive_layer_training.enabled: true` has been measured yet; this post documents the design and exact mechanics.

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

## Honest limits & open questions

- **Not yet benchmarked on GPU:** throughput, peak VRAM, and final validation loss versus standard end-to-end training have not been measured yet.
- **Optimizer state memory:** setting `requires_grad = False` removes gradient computation and parameter updates for frozen blocks (and clears `p.grad = None`), but does **not** automatically evict pre-existing optimizer state buffers.
- **Macro vs layer on looped models:** `auto` chooses `macro` (`prelude`, `core`, `coda`) for looped models because `core` weights are shared across multiple recurrent passes. Switching to `layer` mode is supported and groups `ElrLoopRunner`'s conditioning parameters (`loop_conditioner`, `entry_modulation`, `adaptive_delta`) with the first `core.block.*` layer stage so no parameter is orphaned.
- **Interaction with `use_mixed_depth_loops`:** not yet studied together in a long run.
