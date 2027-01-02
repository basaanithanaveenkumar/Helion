<div align="center">

# HELION

**One checkpoint that scales depth from 56 to 252 effective layers.**

An open, Apache-2.0-licensed PyTorch Elastic Latent Recurrence (ELR) LLM stack uniting looped transformer pretraining (`k = 1..8`), rowwise FP8 single-GPU acceleration, looped MoE multi-token prediction, and commercial-permissive SFT, PPO, and GRPO post-training.

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-helion-ffd21e.svg)](https://huggingface.co/basaanithanaveenkumar/helion)
[![Project Page](https://img.shields.io/badge/Project%20Page-Helion-dc2626.svg)](https://basaanithanaveenkumar.github.io/Helion/)
[![Engineering Blog](https://img.shields.io/badge/Engineering%20Blog-49%20Posts-0f172a.svg)](https://basaanithanaveenkumar.github.io/Helion/blog/)

<img src="docs/blog/assets/helion_elr_architecture.jpg" alt="Helion Elastic Latent Recurrence (ELR) Architecture" width="100%">

</div>

## Overview

Helion combines hybrid sliding-window/global attention with optional depth recurrence (ELR) and sparse MoE routing (`1` shared + `16` routed experts) under a unified, config-driven Warmup-Stable-Decay (WSD) training pipeline:

- **Elastic Depth**: A shared middle core executes `k` times (`k ∈ {1..4, 5, 6, 8}`), trading inference compute for reasoning depth with a single checkpoint
- **Protected `k = 1` Performance**: Adaptive-Delta updates, zero-initialized loop conditioning, and per-step `k = 1` gradient mixing prevent deeper loops from degrading single-pass accuracy
- **Parameter & Memory Efficiency**: Hybrid `SWA-1024 / SWA-2048 / GQA` attention, `Muon8Bit` optimizer, fused/tiled linear cross-entropy, and gradient checkpointing fit 8K training on consumer GPUs

> **Status:** Pretraining is actively in progress. Checkpoints in [`basaanithanaveenkumar/helion`](https://huggingface.co/basaanithanaveenkumar/helion) are base pretraining checkpoints under development; final downstream benchmark scores are not yet published.

## Architecture

```
                    ┌─────────────────────────────────────────┐
                    │   Token Embeddings (65,536 SuperBPE)    │
                    └─────────────────────────────────────────┘
                                         │
                    ┌─────────────────────────────────────────┐
                    │      Prelude (Unique Input Layers)      │  ← SWA-1024 / SWA-2048 / GQA
                    └─────────────────────────────────────────┘
                                         │
              ┌───────────────────────────────────────────────────┐
              │       Recurrent Core (Looped k = 1..k_max)        │
              │  ┌─────────────────────────────────────────────┐  │
              │  │   EntryModulation (RMSNorm + Reinject)      │  │  ← i >= 2
              │  └─────────────────────────────────────────────┘  │
              │                        │                          │
              │  ┌─────────────────────────────────────────────┐  │
              │  │   Hybrid Transformer (Dense or MoE 1+16)    │  │  ← AdaLN / FiLM c_i
              │  └─────────────────────────────────────────────┘  │
              │                        │                          │
              │  ┌─────────────────────────────────────────────┐  │
              │  │   AdaptiveDeltaUpdate (Gated Blend β_i)     │  │  ← pi_i + exit_gate
              │  └─────────────────────────────────────────────┘  │
              └───────────────────────────────────────────────────┘
                                         │
                    ┌─────────────────────────────────────────┐
                    │       Coda (Unique Output Layers)       │  ← Conditioned on (1, k/K)
                    └─────────────────────────────────────────┘
                                         │
                    ┌─────────────────────────────────────────┐
                    │          RMSNorm + LM Head              │
                    └─────────────────────────────────────────┘
```

## Features

- **Model Variants (700M & 8B)**:
  - **Dense (non-looped)**: Standard single-pass baseline
  - **Dense ELR Looped**: Shared recurrent core with `k ∈ {1..4}`, `{1..5}`, `{1..6}`, or `{1..8}`
  - **MoE 17E (non-looped & looped)**: `1` always-active shared expert + `16` routed experts (`top_k = 2`), sigmoid routing with bias balancing

- **ELR Conditioning & Stability**:
  - Sinusoidal `(i/k, k/K)` conditioning vector `c_i` (cached during `eval()` / `no_grad()`)
  - Zero-initialized AdaLN/FiLM modulation heads and gated low-rank adapters
  - Adaptive-Delta state updates with rotating per-step `k = 1` microbatch overrides

- **Architecture Components**:
  - Pre-RMSNorm + QK-Norm + RoPE (`theta = 10000`)
  - Hybrid `SWA-1024`, `SWA-2048`, and full `GQA` with post-SDPA sigmoid gating on SWA layers
  - SwiGLU FFNs and DeepSeek-style auxiliary-loss-free MoE (`1 + 16`)
  - Automatic `FA4 → FA2 → PyTorch SDPA` dispatch and `cut-cross-entropy` fused linear CE

- **Training Infrastructure**:
  - Two-phase disjoint WSD streaming mix (`configs/data/mixes/wsd_pretrain.yaml`)
  - `Muon8Bit` optimizer, BF16 precision, gradient checkpointing, and `save_every_steps = 2000`
  - Automatic Hugging Face checkpoint sync/resume, TensorBoard logging, and Colab/GCP/Race launchers

## Installation

```bash
git clone --recurse-submodules https://github.com/basaanithanaveenkumar/Helion.git
cd Helion
uv sync
```

Optional Docker image (CUDA 12.4 + FlashAttention-2):

```bash
docker build -t helion-cuda:cu124 .
# Optional Hopper/Blackwell (SM90+) build with FlashAttention-4
docker build --build-arg INSTALL_FA4=1 -t helion-cuda:cu124-fa4 .
```

## Quick Start

### Training

```bash
# 700M family (dense, MoE 1+16, and looped k=1..4/5/6/8)
uv run helion-train --config configs/training/pretrain/helion_700m/dense.yaml
uv run helion-train --config configs/training/pretrain/helion_700m/moe_e17_looped_k1_6.yaml

# 8B family (dense, MoE 1+16, and looped k=1..4/5/6/8)
uv run helion-train --config configs/training/pretrain/helion_8b/dense_looped_k1_8.yaml
uv run helion-train --config configs/training/pretrain/helion_8b/moe_e17.yaml

# Resume automatically from Hugging Face
uv run helion-train \
  --config configs/training/pretrain/helion_8b_looped/k1.yaml \
  --resume-from-hf
```

### Section 9 Recipes, Tokenizer & Cloud

```bash
# Run a Section 9 recipe
python -m helion.cli.run --config configs/recipes/pretrain.yaml

# Stage 1 CPU tokenizer study (16k–128k)
helion-tokenizer study --config configs/tokenizer/stage1_study.yaml

# Launch on Google Colab or GCP (dry-run safe)
helion-colab launch --config configs/cloud/colab.yaml --dry-run
helion-cloud launch --config configs/cloud/gcp.yaml --dry-run
```

### Loading a Model in Python

```python
from helion.cli.train import _load_model_from_yaml

model = _load_model_from_yaml("configs/models/helion_700m/dense_looped_k1_4.yaml")
print(f"Unique params: {sum({id(p): p.numel() for p in model.parameters()}.values()):,}")
```

## Project Structure

```
Helion/
├── configs/
│   ├── models/
│   │   ├── helion_700m/          # dense, moe_e17, looped k=1..4/5/6/8
│   │   └── helion_8b/            # dense, moe_e17, looped k=1..4/5/6/8
│   ├── training/pretrain/
│   │   ├── helion_700m/          # mirrored 700M pretrain configs
│   │   └── helion_8b/            # mirrored 8B pretrain configs
│   ├── data/mixes/               # two-phase disjoint WSD data mixes
│   ├── blocks/ · layers/ · losses/ · metrics/ · recipes/ · cloud/
├── src/helion/
│   ├── core/                     # registries, ports, GraphModule, RecipeRunner
│   ├── nn/                       # layers/ (incl. looping/), blocks/, models/
│   ├── losses/ · metrics/        # objectives, regularizers, config-driven metrics
│   ├── data/                     # SuperBPE tokenization, rolling cache, loaders
│   ├── training/                 # Trainer, StepRunner, Muon8Bit, checkpointing
│   ├── evaluation/ · visualization/ · logging_utils/ · hub/ · cloud/ · cli/
├── tests/                        # 1-to-1 mirrored tests + _held_out/
├── docs/                         # specs/, guides/, blog/ (Helion Solar)
├── third_party/
│   └── mixture_of_recursions/    # git submodule
└── MODEL_CARD.md                 # Hugging Face model card
```

## Configuration

### Model Configurations

| Config | Family | Params | `d_model` | Layers | Experts | Loop Range |
| --- | :---: | ---: | :---: | :---: | :---: | :---: |
| `helion_700m/dense.yaml` | 700M | `648.62M` | 2048 | `4+9+4 = 17L` | Dense | `k = 1` |
| `helion_700m/dense_looped_k1_{4,5,6,8}.yaml` | 700M | `697.23M` | 2048 | `4+9+4 = 17L` | Dense | `k ∈ {1..4,5,6,8}` |
| `helion_700m/moe_e17.yaml` | 700M | `643.61M` | 2048 | `4+9+4 = 17L` | `1+16` (`top_k=2`) | `k = 1` |
| `helion_700m/moe_e17_looped_k1_{4,5,6,8}.yaml` | 700M | `692.21M` | 2048 | `4+9+4 = 17L` | `1+16` (`top_k=2`) | `k ∈ {1..4,5,6,8}` |
| `helion_8b/dense.yaml` | 8B | `7.42B` | 3072 | `15+30+15 = 60L` | Dense | `k = 1` |
| `helion_8b/dense_looped_k1_{4,5,6,8}.yaml` | 8B | `7.66B` | 3072 | `15+30+15 = 60L` | Dense | `k ∈ {1..4,5,6,8}` |
| `helion_8b/moe_e17.yaml` | 8B | `7.66B` | 3072 | `20+40+20 = 80L` | `1+16` (`top_k=2`) | `k = 1` |
| `helion_8b/moe_e17_looped_k1_{4,5,6,8}.yaml` | 8B | `7.96B` | 3072 | `20+40+20 = 80L` | `1+16` (`top_k=2`) | `k ∈ {1..4,5,6,8}` |

### Key Hyperparameters

- `max_loops`: Maximum recursion count `K` sampled during training (`4`, `5`, `6`, or `8`)
- `mixed_depth_k1_override_fraction`: Rotating microbatch override fraction ensuring `grad_accum_steps * frac >= 1.0` so `k = 1` runs on every optimizer step
- `save_every_steps`: Default checkpoint interval (`2000` steps)
- `router_bias_rate` / `moe_aux_coeff`: MoE load-balancing knobs (default `0.001` / `0.001`)

## Testing

```bash
# Lint, type-check & run all tests (pre-commit runs ruff + pytest automatically)
.venv/bin/ruff check src tests
.venv/bin/mypy src
.venv/bin/pytest -q

# Run on CPU if the GPU is busy
CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -q
```

## References & Related Work

- [Helion Engineering Blog](https://basaanithanaveenkumar.github.io/Helion/) · [Blog Index](docs/blog/index.md) · [Training Playbook](https://docs.google.com/document/d/1J36v5OlIcsdCWuZdQMEieKGSAC13t55viilkngFRiYA/edit?usp=sharing)
- [Mixture-of-Recursions (NeurIPS 2025)](https://arxiv.org/abs/2507.10524) · [`third_party/mixture_of_recursions`](https://github.com/raymin0223/mixture_of_recursions)
- [Relaxed Recursive Transformers (ICLR 2025)](https://arxiv.org/abs/2410.20672)
- [RoFormer (RoPE)](https://arxiv.org/abs/2104.09864) · [GLU Variants Improve Transformer (SwiGLU)](https://arxiv.org/abs/2002.05202)
- [Guides](docs/guides/creating_configs.md) · [Training Parameters](docs/training_parameters.md) · [Datasets](docs/datasets.md) · [MODEL_CARD.md](MODEL_CARD.md)

## License

Apache-2.0 License — see [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md).
