---
license: apache-2.0
language:
  - en
pipeline_tag: text-generation
library_name: pytorch
tags:
  - llm
  - looped-transformer
  - mixture-of-experts
  - moe
  - elastic-loop-recurrent
  - elr
  - pretraining
  - helion
  - bfloat16
  - muon
  - apache-2.0
---

# Helion

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://github.com/basaanithanaveenkumar/Helion/blob/main/LICENSE)
[![Code](https://img.shields.io/badge/GitHub-Helion-141926.svg)](https://github.com/basaanithanaveenkumar/Helion)
[![Project Page](https://img.shields.io/badge/Blog-Helion%20Solar-d97706.svg)](https://basaanithanaveenkumar.github.io/Helion/)
[![Precision](https://img.shields.io/badge/Precision-BF16%20%2F%20Muon8Bit-0f766e.svg)](#training-procedure)

**Helion** is a family of open, Apache-2.0 **Dense**, **Mixture-of-Experts (MoE, 1+16 = 17 experts)**, and **Elastic-Loop Recurrent (ELR)** language models built for research on elastic test-time compute, depth-recurrent reasoning, and memory-efficient pretraining.

Instead of only scaling parameter count, Helion's looped variants reuse a shared recurrent core `k` times per token (`k ∈ {1..4}`, `{1..5}`, `{1..6}`, or `{1..8}`), allowing a single checkpoint to trade inference compute for deeper reasoning while keeping `k = 1` performance anchored via per-step mixed-depth gradient mixing.

> **Release status:** Pretraining is actively in progress. Checkpoints in `basaanithanaveenkumar/helion` are **base pretraining checkpoints under development**, not final instruction-tuned or safety-aligned releases. Final downstream benchmark scores are **not yet published**.

---

## Model Family

All variants share the same hybrid attention backbone (`SWA-1024`, `SWA-2048`, and full `GQA` with RMSNorm, QK-Norm, and RoPE) and the `super_bpe_64k` (`65,536`-token) byte-level tokenizer.

### 700M Family (`d_model = 2048`, `17L = 4 + 9 + 4`, tied embeddings, `max_seq_len = 8192`)

| Variant | Config | Params (Unique) | FFN / Experts | Loop Range |
| --- | --- | ---: | --- | --- |
| Dense (non-looped) | `helion_700m/dense.yaml` | `648.62M` | SwiGLU (`2816`) | `k = 1` |
| Dense ELR Looped | `helion_700m/dense_looped_k1_{4,5,6,8}.yaml` | `697.23M` | SwiGLU (`2816`) | `k ∈ {1..4,5,6,8}` |
| MoE 17E (non-looped) | `helion_700m/moe_e17.yaml` | `643.61M` | `1` shared + `16` routed (`top_k = 2`, `d_exp = 160`) | `k = 1` |
| MoE 17E ELR Looped | `helion_700m/moe_e17_looped_k1_{4,5,6,8}.yaml` | `692.21M` | `1` shared + `16` routed (`top_k = 2`, `d_exp = 160`) | `k ∈ {1..4,5,6,8}` |

### 8B Family (`d_model = 3072`, untied embeddings, `max_seq_len = 8192`)

| Variant | Config | Layers | Params (Unique) | FFN / Experts | Loop Range |
| --- | --- | :---: | ---: | --- | --- |
| Dense (non-looped) | `helion_8b/dense.yaml` | `15+30+15 = 60L` | `7.42B` | SwiGLU (`9216`) | `k = 1` |
| Dense ELR Looped | `helion_8b/dense_looped_k1_{4,5,6,8}.yaml` | `15+30+15 = 60L` | `7.66B` | SwiGLU (`9216`) | `k ∈ {1..4,5,6,8}` |
| MoE 17E (non-looped) | `helion_8b/moe_e17.yaml` | `20+40+20 = 80L` | `7.66B` | Dense edges (`6144`) + Core `1+16` (`top_k = 2`, `d_exp = 384`) | `k = 1` |
| MoE 17E ELR Looped | `helion_8b/moe_e17_looped_k1_{4,5,6,8}.yaml` | `20+40+20 = 80L` | `7.96B` | Dense edges (`6144`) + Core `1+16` (`top_k = 2`, `d_exp = 384`) | `k ∈ {1..4,5,6,8}` |

Additional legacy/ablation configs (`helion_700m_looped/k4.yaml`, `helion_8b_looped/k1.yaml`, `helion_8b_looped/k4.yaml`, `helion_8b_looped/k1_4_uniform.yaml`) remain available for controlled ablations.

---

## Architecture

```mermaid
flowchart LR
    TOK["token_ids\n(B, T)"] --> EMB["Token Embedding\nvocab = 65,536"]
    EMB --> PRE["Prelude\n(SWA-1024 / SWA-2048 / GQA)"]
    PRE --> CORE["Recurrent Core (Dense or MoE 1+16)\nLooped k ∈ {1..k_max} with ELR Modulation"]
    CORE --> CODA["Coda\n(SWA / GQA)"]
    CODA --> NORM["RMSNorm"]
    NORM --> HEAD["Causal LM Head\nlogits (B, T, V)"]
```

- **Hybrid Sliding-Window + Global Attention:** Alternates `SWA-1024`, `SWA-2048`, and full `GQA` layers (`24Q/8KV` on 8B, `16Q/4KV` on 700M) with RMSNorm, QK-Norm, RoPE (`theta = 10000`), and post-SDPA sigmoid output gating on SWA layers.
- **Elastic-Loop Recurrent (ELR) Core:**
  - `prelude` runs once to produce anchor state `h_in`.
  - `core` executes `k` iterations conditioned on `(τ_i = i/k, κ = k/k_max)` with `d_cond = 256`.
  - `EntryModulation` RMS-normalizes recurrent state from loop 2 onward with learned scale `λ_e(c)`, anchor re-injection `η(c)·h_in`, and shift `μ_e(c)` (`entry_shift: true` on 8B dense).
  - `AdaptiveDeltaUpdate` learns per-token, per-channel step sizes between loops.
- **Auxiliary-Loss-Free Balanced MoE (17 Experts):** `1` always-active shared expert + `16` routed experts (`top_k = 2`), sigmoid router scoring with dynamic bias balancing (`router_bias_rate = 0.001`) and lightweight auxiliary loss (`moe_aux_coeff = 0.001`).
- **Kernels & Efficiency:** `FusedLinearCrossEntropy` (`cut-cross-entropy` CUDA path with pure-PyTorch tiled fallback), automatic `FA4 → FA2 → PyTorch SDPA` attention dispatch, gradient checkpointing, and `Muon8Bit` optimizer.

---

## Training Procedure

- **Curriculum:** Two-phase, **100% disjoint** Warmup-Stable-Decay (WSD) streaming mix (`configs/data/mixes/wsd_pretrain.yaml`), tokenized offline with `super_bpe_64k`:
  - **Phase 1 — Stable Foundation (`45%` English / `40%` Code / `15%` Math, 8 datasets):** `fineweb_edu`, `mixturevitae`, `cosmopedia`, `common_corpus`, `ultradata_math`, `swallow_code_v2`, `ultradata_code_l2_py`, `stackv2_edu_python`.
  - **Phase 2 — High-Purity Cooldown (`38%` Prose / `32%` Code / `30%` Math, 9 disjoint datasets):** `finepdfs_edu`, `nemotron_specialized_generative`, `nemotron_specialized_fact_seeking`, `finemath_4plus`, `proof_pile_2_algebraic_stack`, `numinamath_cot`, `opc_annealing_corpus`, `nemotron_code_concepts`, `nemotron_unconditional_algo`.
  - **Validation:** `12.5M` tokens split equally across `english`, `code`, and `math`.
- **Precision & Optimizer:** `bfloat16` mixed precision with `Muon8Bit` (Newton-Schulz orthogonalized momentum + 8-bit auxiliary AdamW).
- **Per-Step `k = 1` Anchoring:** Mixed-depth looped runs enforce `grad_accum_steps × mixed_depth_k1_override_fraction >= 1.0` (e.g., `grad_accum_steps = 2`, `frac = 0.5`), guaranteeing a rotating `k = 1` microbatch in **every optimizer step** so shallow-depth performance does not drift.
- **Checkpointing:** Default `save_every_steps = 2000`, atomic writes to `latest.pt` and `best_*.pt`, periodic background sync to Hugging Face (`interval_hours = 2.0`, `push_on_best = true`), plus `dataloader_state.json` and TensorBoard logs (`tb/`).
- **Licensing:** Only commercial-friendly permissive datasets and libraries (`MIT`, `Apache-2.0`, `BSD-2/3-Clause`, `PSF-2.0`, `ISC`).

---

## Evaluation Status

Downstream benchmark evaluations (`lm-eval-harness`, coding, and math suites) are **pending completion of pretraining**. Tracked validation metrics logged during training:

| Metric | Direction | Split |
| --- | :---: | --- |
| `val/loss` | min | Overall |
| `val/next_token_error_rate` | min | Overall |
| `val/domain_loss/english` | min | English |
| `val/domain_loss/code` | min | Code |
| `val/domain_loss/math` | min | Math |

---

## Quick Start & Resuming

### Train a Variant

```bash
# 700M family
uv run helion-train --config configs/training/pretrain/helion_700m/dense.yaml
uv run helion-train --config configs/training/pretrain/helion_700m/moe_e17_looped_k1_6.yaml

# 8B family
uv run helion-train --config configs/training/pretrain/helion_8b/dense_looped_k1_8.yaml
uv run helion-train --config configs/training/pretrain/helion_8b/moe_e17.yaml
```

### Resume from Hugging Face

```bash
uv run helion-train \
  --config configs/training/pretrain/helion_8b_looped/k1.yaml \
  --resume-from-hf
```

Each run directory in this repository contains:

| File | Description |
| --- | --- |
| `latest.pt` | Latest model, optimizer, scheduler, loader, and RNG state |
| `best_*.pt` | Best checkpoints per tracked validation metric |
| `dataloader_state.json` | Resumable streaming pointer (`latest_step`, `epoch`, `phase`, `producer_state`) |
| `tb/` | Timestamped TensorBoard event files |

When resuming into a model with newly added parameters (e.g., enabling `entry_shift: true`), pass `--new-param-warmup-steps <N>` to warm up only unmatched parameters before unfreezing the full model.

---

## Intended Uses, Limitations & Bias

### Intended Uses
- Research on looped/recurrent transformers, elastic inference compute, and sparse MoE routing.
- Reproducible ablations comparing Dense vs MoE (`1+16`) and non-looped vs looped (`k = 1..{4,5,6,8}`) pretraining under a shared WSD data mix.

### Out-of-Scope Uses
- Direct production deployment in user-facing or high-stakes systems without instruction tuning, safety alignment, and rigorous evaluation.

### Known Limitations
- Base pretraining checkpoints are **not** instruction-tuned, RLHF/RLVR-aligned, or safety-filtered.
- Models may hallucinate facts, produce buggy code, or reflect biases present in web-scale pretraining text.
- Last-loop KV caching and self-speculative decoding are planned but not yet implemented in the training codebase.

---

## Related Work & Acknowledgments

- Inspired in part by elastic/recurrent transformer research including [Mixture of Recursions](https://github.com/raymin0223/mixture_of_recursions) (vendored under `third_party/mixture_of_recursions`).
- Uses Apple `cut-cross-entropy` (Apache-2.0) for tiled/fused linear cross-entropy.

---

## Links & Citation

- **Source Code:** [github.com/basaanithanaveenkumar/Helion](https://github.com/basaanithanaveenkumar/Helion)
- **Engineering Blog:** [basaanithanaveenkumar.github.io/Helion](https://basaanithanaveenkumar.github.io/Helion/)
- **License:** Apache-2.0 (`LICENSE` and `NOTICE.md`)

```bibtex
@misc{helion2026,
  title  = {Helion: Dense, MoE, and Elastic-Loop Recurrent Hybrid Language Models},
  author = {Helion Contributors},
  year   = {2026},
  url    = {https://github.com/basaanithanaveenkumar/Helion}
}
```
