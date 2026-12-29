---
license: apache-2.0
language:
  - en
pipeline_tag: text-generation
library_name: pytorch
tags:
  - llm
  - looped-transformer
  - elastic-loop-recurrent
  - elr
  - pretraining
  - helion
  - bfloat16
  - muon
---

# Helion ELR Looped Language Models

**Helion** is a family of Elastic-Loop Recurrent (ELR) hybrid dense language models trained with **Warmup-Stable-Decay (WSD)** pretraining on a stratified, disjoint English / Code / Math dataset mix.

Rather than adding more parameters to get deeper reasoning, Helion runs a shared middle block of transformer layers `k ∈ {1, 2, 3, 4}` times per token — allowing a single checkpoint to trade inference compute for accuracy.

> **Repository status:** Pretraining is actively in progress. Final benchmark scores and downstream evaluation numbers are **not yet published**; do not treat checkpoints in `basaanithanaveenkumar/helion` as final instruction-tuned releases.

---

## Model Variants

| Spec | Helion 8B ELR Looped | Helion 700M ELR Looped GQA |
| --- | --- | --- |
| Unique parameters | ~7.66B (`7,657,792,000`) | ~700M |
| Layer layout (Prelude + Core + Coda) | `15 + 30 + 15 = 60` layers | `4 + 9 + 4 = 17` layers |
| Effective depth (`k = 1 / 2 / 4`) | `60 / 90 / 150` layers | `17 / 26 / 44` layers |
| Hidden dimension (`d_model`) | `3072` | `2048` |
| Attention heads (`Q / KV`) | `24 / 8` (GQA + SWA 1024/2048) | `16 / 4` (GQA + SWA 1024/2048) |
| FFN hidden dim (SwiGLU) | `9216` | `2816` |
| Vocabulary size | `65,536` (`super_bpe_64k`, untied) | `65,536` (`super_bpe_64k`, tied) |
| Max context length | `8192` tokens | `8192` tokens (`4096` in 700M run config) |
| Positional encoding | RoPE (`theta = 10000`) + QK-Norm | RoPE (`theta = 10000`) + QK-Norm |
| ELR conditioning | `d_cond = 256`, `entry_shift = true`, `loop1_scale = 1.0` | `d_cond = 256`, `loop1_scale = 1.0` |

---

## Architecture Highlights

- **Hybrid Sliding-Window + Global Attention:** Alternates `SWA-1024`, `SWA-2048`, and full `GQA` layers with RMSNorm, QK-Norm, and post-SDPA sigmoid output gating on SWA layers.
- **Elastic-Loop Recurrent (ELR) Core:**
  - `prelude` runs once to produce `h_in`.
  - `core` runs `k` times using sinusoidal loop conditioning `(τ_i = i/k, κ = k/K)`.
  - `EntryModulation` RMS-normalizes the recurrent state from loop 2 onward with learned scale `λ_e(c)`, anchor re-injection `η(c)·h_in`, and shift `μ_e(c)` (`entry_shift: true` on 8B). Loop 1 uses `loop1_scale = 1.0` (`z₁ = 2·h_in`).
  - `AdaptiveDeltaUpdate` learns per-token, per-channel step sizes between loops.
  - `coda` runs once conditioned on `(1, k/K)`.
- **Memory-Efficient Training:**
  - `FusedLinearCrossEntropy` (Apple `cut-cross-entropy`, Apache-2.0 CUDA path with pure-PyTorch tiled fallback).
  - Automatic attention backend dispatch (`FlashAttention-4` on Hopper/Blackwell, `FlashAttention-2` on Ampere, `PyTorch SDPA` fallback).
  - `Muon8Bit` optimizer with BF16 mixed precision and gradient checkpointing.

---

## Training Data

Pretraining uses `configs/data/mixes/wsd_pretrain.yaml` — a **two-phase, 100% disjoint** weighted streaming mix tokenized with `super_bpe_64k`:

- **Phase 1 — Stable Foundation (`45%` English / `40%` Code / `15%` Math, 8 datasets):**
  `fineweb_edu`, `mixturevitae`, `cosmopedia`, `common_corpus`, `ultradata_math`, `swallow_code_v2`, `ultradata_code_l2_py`, `stackv2_edu_python`.
- **Phase 2 — High-Purity Cooldown / Annealing (`38%` Prose / `32%` Code / `30%` Math, 9 disjoint datasets):**
  `finepdfs_edu`, `nemotron_specialized_generative`, `nemotron_specialized_fact_seeking`, `finemath_4plus`, `proof_pile_2_algebraic_stack`, `numinamath_cot`, `opc_annealing_corpus`, `nemotron_code_concepts`, `nemotron_unconditional_algo`.
- **Validation:** `12.5M` tokens split equally across `english`, `code`, and `math`.

### Loop-Count Schedules

- **Phase-marker (`k1.yaml`):** `k = 1` throughout WSD Phase 1, then uniform `k ∈ {1, 2, 3, 4}` with a `10%` `k = 1` override once `phase1.done` is written.
- **Fixed `k = 4` (`k4.yaml`):** pins `k = 4` on 100% of steps for both 8B and 700M.
- **Uniform (`k1_4_uniform.yaml`):** samples `k ∈ {1..4}` uniformly from step 1 with a `10%` `k = 1` override.

---

## Repository Contents & Resuming

Each synced run folder on Hugging Face contains:

- `latest.pt` — latest model, optimizer, scheduler, loader, and RNG checkpoint
- `best_*.pt` — best checkpoints per tracked validation metric
- `dataloader_state.json` — human-readable resume pointer (`latest_step`, `epoch`, `loader_step`, `phase`, `producer_state`)
- `tb/` — timestamped TensorBoard event files (`*_latest_<YYYYMMDD_HHMMSS>`)

Resume automatically from Hugging Face:

```bash
uv run helion-train \
  --config configs/training/pretrain/helion_8b_looped/k1.yaml \
  --resume-from-hf
```

If resuming into a model with newly added parameters (e.g. enabling `entry_shift: true` on an older checkpoint), pass `--new-param-warmup-steps <N>` to warm up only the unmatched parameters before unfreezing the full model.

---

## Intended Use & Limitations

- **Intended use:** Research on looped transformers, elastic inference compute, WSD pretraining curricula, and memory-efficient optimizers.
- **Not yet evaluated:** These are base pretraining checkpoints under active development; they are **not** safety-aligned, instruction-tuned, or benchmarked for production deployment.
- **Known limitations:**
  - May hallucinate facts, generate incorrect code, or reproduce biases present in web pretraining corpora.
  - Last-loop KV caching and self-speculative decoding are not yet implemented in the training codebase.
  - Post-training (SFT, depth distillation, and RLVR/GRPO via `helion.rl`) is not yet completed for these checkpoints.

---

## Links & Citation

- **Source code:** [github.com/basaanithanaveenkumar/Helion](https://github.com/basaanithanaveenkumar/Helion)
- **License:** Apache-2.0 (see repository `LICENSE` and `NOTICE.md`)
- **Hugging Face repo:** `basaanithanaveenkumar/helion`

```bibtex
@misc{helion2026,
  title  = {Helion: Elastic-Loop Recurrent Hybrid Language Models},
  author = {Helion Contributors},
  year   = {2026},
  url    = {https://github.com/basaanithanaveenkumar/Helion}
}
```
