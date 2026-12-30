# Symmetric 15+30+15 `G/W/L` Architecture & Honest ELR/Koi-4B Audit

## Why

A language model needs two different kinds of attention: **local attention** (fast, cheap, great at syntax and nearby words) and **global attention** (reads the whole 8,192-token context so distant facts and definitions connect). When those layers are stacked naively, long sequences either lose global context between local blocks or pay too much memory for full attention everywhere.

In Elastic-Loop Recurrent (ELR) models, we also want **one checkpoint** that runs cleanly at `k = 1` loop (matching a standard 60-layer model) and improves steadily at `k = 2, 4, 8` loops — without breaking the 1-loop baseline.

## What

Helion's **7B family** (all 10 dense + MoE 17E models) and **8B dense family** (all 5 models) now use a symmetric **60-layer (`15 + 30 + 15`)** hybrid attention stack:

- **`PRELUDE (15)`:** `G G | W L L L L W | G | W L L L W | G`
- **`CORE (30)`:** `G | W L L L L W | G | W L L L L W | G | W L L L L W | G | W L L L L L W | G`
- **`CODA (15)`:** `G | W L L L W | G | W L L L L W | G G`

where **`G`** = full Grouped-Query Attention (GQA, full 8K context), **`W`** = Sliding Window Attention with window `2048` (SWA-2048), and **`L`** = Sliding Window Attention with window `1024` (SWA-1024).

All **15** models validated on `meta` device with exact `G/W/L` sequences and exact `ElrSublayerModulator` counts (**`0` in Prelude, `30` in Core, `15` in Coda** on looped variants):

| Model Family | Non-Looped Unique Params | ELR Looped Unique Params | FFN / Experts |
| --- | ---: | ---: | --- |
| `helion_7b/dense*` | `6.886B` | `7.121B` | SwiGLU `8192` |
| `helion_7b/moe_e17*` | `6.764B` | `6.998B` | Edge `6144` + Core `1+16` (`top_k=2`, `d_exp=576`) |
| `helion_8b/dense*` | `7.453B` | `7.687B` | SwiGLU `9216` |

*(The 80-layer `helion_8b/moe_e17*` family was intentionally left unchanged at `20 + 40 + 20`.)*

A tiny CPU end-to-end test (`model_dim=32`, full `15 + 30 + 15` topology, `entry_shift=True`) verified **step-0 zero-init identity** across `k = 1, 4, 8` (`atol=1e-5`), **pairwise distinct logits** across `k = 1, 2, 4, 8` once perturbed, and **finite non-zero gradients** across `loop_conditioner`, `entry_modulation` (`scale`, `shift`, `reinject`), `adaptive_delta` (`w_beta`, `gamma`, `exit_gate`), `core` modulators, and `coda` modulators (`16 passed in 5.63s`).

---

## How & Design Principles

Think of each `| W L L L L W |` group as a **local funnel** bounded by **global anchors (`G`)**:

1. **Global bookends (`G G` at start and end).** Tokens first mix across the full sequence immediately after embedding (`G G` in Prelude) and do a final full-context synthesis right before predicting logits (`G G` in Coda).
2. **Exact Prelude/Coda mirror symmetry.** Prelude (`2 + 6 + 1 + 5 + 1 = 15L`) and Coda (`1 + 5 + 1 + 6 + 2 = 15L`) are palindromes of each other, giving balanced capacity for feature extraction before looping and decoding after looping.
3. **SWA-2048 brackets around SWA-1024 cores.** Each window transition steps smoothly from global (`G`) → medium (`W`, 2048) → tight local (`L`, 1024) → medium (`W`, 2048) → global (`G`), so local layers refine high-frequency syntax while global anchors propagate distant facts.
4. **50% looped Core (`15 + 30 + 15`).** Half the unique layers sit inside the shared recurrent block (`core_block`). At `k = 1`, every unique layer executes once (`60L`). At `k = 2 / 4 / 8`, total executed depth scales to **`90L / 150L / 270L`** with zero extra parameters.
5. **Unconditioned Prelude, conditioned Core & Coda.** `prelude` produces the clean anchor `h_in`. Each loop pass `i` in `core` receives `c_i` from `(i/k, k/K)`. `coda` receives the final loop's conditioning vector `c_last = (1, k/K)` so decoding knows how much refinement occurred.
6. **Zero-initialized ELR & Adaptive-Delta.** `scale`, `shift`, `out`, `gate`, `reinject`, and `exit_gate` all start at zero — guaranteeing loops `2..k` are exact no-ops at step 0 and never shock a 1-loop checkpoint.

```mermaid
flowchart TD
    EMB["Token Embedding (65,536 x 3072)"] --> PRE["PRELUDE (15L, unconditioned): G G | W L L L L W | G | W L L L W | G"]
    PRE -->|"anchor h_in"| ENTRY["EntryModulation (loop 1: 2*h_in; loop i>=2: RMSNorm + scale + shift + reinject)"]
    ENTRY --> CORE["CORE (30L, AdaLN c_i): G | W L L L L W | G | W L L L L W | G | W L L L L W | G | W L L L L L W | G"]
    CORE --> DELTA["AdaptiveDeltaUpdate: s_i = s_{i-1} + (pi_i + exit_gate(c_i)) * beta_i * (r_i - s_{i-1})"]
    DELTA -->|"repeat k times"| ENTRY
    DELTA -->|"c_last = (1, k/K)"| CODA["CODA (15L, conditioned): G | W L L L W | G | W L L L L W | G G"]
    CODA --> HEAD["Final RMSNorm + Untied LM Head (3072 x 65,536)"]
```

*Caption: Every dense and MoE 17E 7B model (plus 8B dense) executes this exact 15+30+15 symmetric stack. At `k = 1`, total depth is 60L; at `k = 8`, the core loops 8 times for 270 effective layers.*

---

## Honest ELR / Koi-4B Audit (`700m` vs `7b` vs `8b`)

| ELR / Koi-4B Methodology | `700m` | `7b` | `8b` | Notes |
| --- | :---: | :---: | :---: | --- |
| Three-Block Partitioning (`prelude + core + coda`) | Yes (`4+9+4`) | **Yes (`15+30+15` G/W/L)** | **Yes (`15+30+15` dense; `20+40+20` MoE)** | Exact 50% looped core on 7B & 8B |
| Adaptive-Delta State Update | Yes | Yes | Yes | Built into `ElrLoopRunner` |
| Zero-Init Loop Conditioning (`LoopConditioner` + `ElrSublayerModulator`) | Partial | **Yes (`entry_shift: true`)** | Dense: **Yes** / MoE: Partial | `700m` & `8b MoE` do not yet set `entry_shift: true` |
| Within-Step `k = 1` Gradient Mixing | Yes (`ensure_these_k_everystep: [1]`) | **Yes (`ga=4`, SplitMix64 bag)** | **Yes (`ga=4`, SplitMix64 bag)** | Decorrelated from English/Code/Math domains |
| Delayed Mixed-Depth (`phase_marker`) | Default is `uniform` | Default is `uniform` | `k1.yaml` uses `phase_marker`; suite uses `uniform` | Supported in `StepRunner`; flip `mixed_depth_mode` to delay |
| Cross-Loop Route Replay (MoE speed optimization) | No | No | No | Not yet implemented |
| Last-Loop KV Caching (1-loop inference KV memory) | No | No | No | Not yet implemented |
| Mixed-Depth SFT & `4:1:1:1` Curriculum RLVR | No | No | No | `src/helion/rl/` exists; full Koi-4B post-training pipeline not yet run |

## Limits & Open Questions

- **No GPU training numbers yet:** All verification here is structural (`meta` device), unit-level (CPU `15+30+15` tiny forward/backward), and schema-validated — no loss curve or throughput comparison against the previous `hybrid_core_unit` layout has been measured on a GPU yet.
- **Efficiency & post-training gaps:** Cross-loop MoE route replay, last-loop inference KV caching, and the full Koi-4B SFT + curriculum RLVR stages remain open work.
- **Consistency follow-up:** Enabling `entry_shift: true` on `700m` and `8b MoE` would bring all families into parity with `7b` and `8b` dense.
