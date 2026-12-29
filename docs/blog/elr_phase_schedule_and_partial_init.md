# ELR Phase-Marker Loop Scheduling, Exact Paper Defaults & Partial-Init Warmup

## Why

Looped language models (models that reuse a shared middle block of layers `k` times per token) face two practical problems during pretraining:

1. **When to turn on looping.** On a streaming dataset with no fixed step count (`max_steps: null`), a step-fraction warmup cannot know when Phase 1 ends. Running `k ∈ {1..4}` uniformly from step 1 also hurts `k = 1` accuracy unless a small share of updates stay at `k = 1`.
2. **How to evolve a checkpoint safely.** When a model gains a new parameter — like the `μ_e(c)` entry-modulation shift head — strict checkpoint loading fails. Dropping the checkpoint wastes days of GPU compute; unfreezing everything on step 1 lets noisy new gradients disturb already-trained weights.

## What

Across **PRs #91 and #92** (and `loop1_scale` in **PR #93**), Helion adopted four paper-aligned decisions for the 8B Elastic-Loop Recurrent (ELR) model:

- **`entry_shift: true`** wired through the node-graph `ElrLoopRunner` and enabled in `configs/models/helion_8b_elr_looped.yaml`.
- **`loop1_scale: 1.0` default** in `EntryModulation`, `ElrLoopRunner`, and `ElrLoopedLM` — matching the paper's `z₁ = 2·h_in` (still switchable to `0.5`).
- **`mixed_depth_mode: phase_marker`** — stays at `k = 1` during Warmup-Stable-Decay (WSD) Phase 1 and switches to uniform `k ∈ {1..4}` with a **`10%` `k = 1` override** the moment `phase1.done` appears.
- **`PartialCheckpointLoader` + `NewParamWarmupScheduler`** — loads matching-name, matching-shape tensors from `init_from`, warms up **only** the unmatched parameters for `new_param_warmup_steps`, then unfreezes the full model.

All unit tests pass (`1,084 passed`, `ruff` clean). **These 8B changes have not yet been benchmarked on a GPU**, so no loss or throughput numbers are claimed here.

---

## 1. Exact Paper Entry Modulation (`entry_shift` & `loop1_scale`)

Think of the recurrent block as a refinement loop editing a draft essay `s`:

- At **loop 1**, the model adds the saved input representation `h_in` to the starting state `s_0 = h_in`, giving `s̃₁ = 2·h_in`. Previously, Helion multiplied this by `loop1_scale = 0.5` so loop 1 saw `h_in`. Changing the default to **`1.0`** passes `s̃₁ = 2·h_in` directly, matching the paper.
- From **loop 2 onward**, `EntryModulation` RMS-normalizes `s̃`, scales it by `1 + λ_e(c)`, re-injects `η(c)·h_in`, and — with `entry_shift: true` — adds a learned shift `μ_e(c)`.

Because `λ_e`, `η`, and `μ_e` are all zero-initialized, turning on `entry_shift: true` leaves the model's outputs unchanged at step 0.

## 2. Phase-Marker Loop Schedule

```mermaid
flowchart LR
    P1["WSD Phase 1 (8 datasets)\nphase1.done absent"] -->|"k = 1 only"| M["Producer writes\nphase1.done"]
    M --> P2["WSD Phase 2 (9 disjoint datasets)\nphase1.done present"]
    P2 -->|"Uniform k ∈ {1,2,3,4}\n+ 10% k=1 override"| DONE["Pretrain Complete"]
```

*Caption: The loop schedule tracks the actual data boundary (`phase1.done`) rather than guessing a step count. `wsd_pretrain.yaml` remains the default mix, so Phase 1 flows directly into Phase 2.*

Why a **10% `k = 1` override**? The ELR paper (Section 6.4) reports that pure uniform sampling across `k ∈ {1..4}` degrades `k = 1` loss (`+0.0225` vs baseline). Helion's cumulative microbatch schedule applies the override at an exact long-run fraction `f = 0.1` even when `grad_accum_steps` is small.

## 3. Partial Checkpoint Loading & New-Param Warmup

When loading a checkpoint with `init_from` (never with `resume_from`, which stays strictly checked):

1. `PartialCheckpointLoader` compares every key against `model.state_dict()`, copying only matching-name, matching-shape tensors.
2. It logs exact counts of `matched`, `missing`, `shape_mismatch`, and `unexpected` keys.
3. If unmatched parameters exist and `new_param_warmup_steps > 0`, `NewParamWarmupScheduler` sets `requires_grad = False` on all matched parameters for steps `1..new_param_warmup_steps` — letting the new heads adapt first, just like a vision-language projector warmup.
4. After step `new_param_warmup_steps`, it unfreezes the entire model. Warmup state is saved inside checkpoints so `--resume` picks up cleanly.

## Limits & What Is Still Open

- **Unbenchmarked on GPU:** neither `entry_shift: true` nor `loop1_scale = 1.0` has been measured in a full 8B training run yet.
- **No dynamic grafting:** conditioning heads are instantiated at step 0 (zero-initialized) rather than physically added at the Phase 1→2 switch.
- **Single-GPU override:** the `10%` `k = 1` override runs per microbatch rather than across data-parallel ranks (equivalent on 1 GPU).
- **700M config untouched:** `helion_700m_elr_looped_gqa_bf16_muon8bit.yaml` was left unchanged while a 700M run was active.
