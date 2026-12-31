# Helion 2 Looped Blocks Architecture: Two ELR Cores Separated by One GQA Bridge

## Why

Looped transformers reuse a single shared middle stack (`core`) multiple times to gain effective depth without paying for extra unique parameters. In Helion's single-core models, every recurrent iteration applies the exact same `core` block from start to finish before handing hidden states to the `coda`.

Putting a single **unlooped** full-context **Grouped-Query Attention (GQA)** layer in the middle splits that recurrent core into two distinct **Execution-Length-Robust (ELR)** looped blocks:

- The first looped core (`core_first`) can iteratively refine local and early global features before information is consolidated.
- The unlooped `bridge_gqa` layer performs a dedicated, one-pass causal GQA synchronization step that is never shared across loop iterations.
- The second looped core (`core_second`) can then iteratively refine representations on top of that bridged context.

This gives researchers a clean, apples-to-apples family of **48 model configurations** and **49 pretraining configurations** across all six Helion model scales (`700M` through `8B`), both dense and **Mixture-of-Experts (MoE)** (`17E`: 1 shared + 16 routed experts), and all four loop caps (`k = 1..4`, `1..5`, `1..6`, `1..8`).

## What

- **48 new model YAMLs** under `configs/models/two_looped_blocks/<tier>/<family>_two_looped_k1_<k>.yaml` (`helion_700m`, `helion_1b`, `helion_2b`, `helion_5b`, `helion_7b`, `helion_8b` × `{dense, moe_e17}` × `k1_{4,5,6,8}`).
- **49 new pretraining YAMLs** under `configs/training/pretrain/two_looped_blocks/<tier>/`, mirroring every looped pretrain config plus the single-GPU Blackwell FP8 run config `configs/training/pretrain/two_looped_blocks/helion_7b/dense_two_looped_k1_8_fp8_rtx6000.yaml`.
- **Zero edits** to any existing `configs/models/helion_*/` or `configs/training/pretrain/helion_*/` files.
- **Minimal multi-core engine support** in two helpers while preserving 100% single-core backward compatibility:
  - `TorchTitanFp8Preparer._find_block_containers` discovers `prelude`, `core_first.block`, `bridge_gqa`, `core_second.block`, and `coda` when `exec_order` contains any looped block (`ElrLoopRunner`), keeping `core` compiled once for all loop counts `k`.
  - `ProgressiveLayerScheduler` detects multi-core looped models via `ElrLoopRunner` / `max_loops` and schedules all non-embed/head stages in `exec_order` order for both `macro` and `layer` granularities.
- **Non-colliding MoE auxiliary loss outputs**: every `moe_e17` model prefixes its routed-expert auxiliary losses with `core_first_` and `core_second_`.

![Helion 2 Looped Blocks Architecture](assets/two_looped_blocks_architecture_diagram.jpg)

*Notice the single teal `Bridge GQA` layer sitting between the two amber ELR-looped cores (`Core First` and `Core Second`). Because `Bridge GQA` is unlooped, it executes once per forward pass regardless of `k`.*

## Architecture Pipeline

Every variant follows the same eight-node graph:

```text
embed -> prelude -> core_first (loop: 2, elr) -> bridge_gqa (1L unlooped GQA) -> core_second (loop: 2, elr) -> coda -> final_norm -> lm_head
```

- **Abbreviations expanded:**
  - **ELR (Execution-Length-Robust):** conditioning each recurrent loop iteration on its loop index and total depth so the same weights behave cleanly across `k ∈ {1..max_loops}`.
  - **GQA (Grouped-Query Attention):** attention where multiple query heads share fewer key/value heads, reducing Key-Value (KV) cache memory while keeping full causal context.
  - **MoE (Mixture-of-Experts):** replacing dense feed-forward networks in the core with 1 shared + 16 routed experts (`top_k = 2`), with `route_replay: true` inside each looped core.
  - **FP8 (8-bit Floating Point):** dynamic scaling quantization via `torchao` for faster single-GPU training on Blackwell (`RTX PRO 6000`).

## All 6 Tiers: Single-Core vs. 2 Looped Blocks

Each tier splits its original recurrent core into two balanced ELR-looped halves separated by one unlooped dense causal GQA layer (`gqa_dense` or `dense_gqa_layer`). At the default `loop: 2` setting:

| Tier | Family | Single-Core `num_layers` / `effective_depth` | Core Split (`Core 1` / `Bridge` / `Core 2`) | 2-Looped `num_layers` | 2-Looped `effective_depth` (`loop=2`) |
| --- | --- | --- | --- | --- | --- |
| `helion_700m` | `dense`, `moe_e17` | `17 / 26` (`4 + 9×2 + 4`) | `4L / 1L / 4L` | **17** | **25** (`4 + 8 + 1 + 8 + 4`) |
| `helion_1b` | `dense`, `moe_e17` | `20 / 30` (`5 + 10×2 + 5`) | `5L / 1L / 5L` | **21** | **31** (`5 + 10 + 1 + 10 + 5`) |
| `helion_2b` | `moe_e17` | `20 / 30` (`5 + 10×2 + 5`) | `5L / 1L / 5L` | **21** | **31** (`5 + 10 + 1 + 10 + 5`) |
| `helion_2b` | `dense` | `40 / 60` (`10 + 20×2 + 10`) | `10L / 1L / 10L` | **41** | **61** (`10 + 20 + 1 + 20 + 10`) |
| `helion_5b` | `dense`, `moe_e17` | `40 / 60` (`10 + 20×2 + 10`) | `10L / 1L / 10L` | **41** | **61** (`10 + 20 + 1 + 20 + 10`) |
| `helion_7b` | `dense`, `moe_e17` | `56 / 84` (`14 + 28×2 + 14`) | `14L / 1L / 14L` | **57** | **85** (`14 + 28 + 1 + 28 + 14`) |
| `helion_8b` | `dense` | `60 / 90` (`15 + 30×2 + 15`) | `15L / 1L / 15L` | **61** | **91** (`15 + 30 + 1 + 30 + 15`) |
| `helion_8b` | `moe_e17` | `80 / 120` (`20 + 40×2 + 20`) | `20L / 1L / 20L` | **81** | **121** (`20 + 40 + 1 + 40 + 20`) |

> **Why `helion_700m` keeps `17` unique layers:** its original 9-layer core (`gqa_a, s1_a, s2_a, s1_b, gqa_b, s1_c, s2_b, s1_d, gqa_c`) already had a central `gqa_b` layer, which becomes the unlooped `bridge_gqa` between two 4-layer halves. All other tiers insert one dedicated unlooped dense GQA bridge between two equal halves, adding `+1` unique layer and `+1` effective depth.

> **Balanced 5L/5L split on `1b` and `2b/moe_e17`:** the original 10-layer core had `s1_b` with `stack: 2` (`6L` left / `4L` right). Moving one `swa_1024` layer from `s1_b` to `s1_c` gives symmetric `5L / 1L / 5L` blocks.

## Model YAML Excerpt (`helion_7b_dense_two_looped_k1_8`)

```yaml
models:
  helion_7b_dense_two_looped_k1_8:
    inputs:
      token_ids:
        shape: [B, T]
        dtype: int64
    sequence:
      - name: embed
        type: token_embedding_block
      - name: prelude
        type: prelude_block
      - name: core_first
        type: core_first_block
        loop: 2
        loop_mode: elr
        max_loops: 8
        d_cond: 256
        low_rank: 256
        entry_shift: true
        use_gradient_checkpointing: true
      - name: bridge_gqa
        type: gqa_dense
      - name: core_second
        type: core_second_block
        loop: 2
        loop_mode: elr
        max_loops: 8
        d_cond: 256
        low_rank: 256
        entry_shift: true
        use_gradient_checkpointing: true
      - name: coda
        type: coda_block
      - name: final_norm
        type: output_norm
        eps: 1.0e-06
      - name: lm_head
        type: causal_lm_head
        tie_embeddings: false
        use_norm: false
    outputs:
      logits:
        from: lm_head.logits
        shape: [B, T, V]
        dtype: floating
```

## Honest Limits & Open Items

- **CPU validation only:** these variants have been validated structurally (graph expansion, port validation, `TrainConfig` loading) and numerically on scaled-down CPU models. No full-scale `7B` or `8B` GPU pretraining run or loss comparison against the single-core baseline has been executed yet.
- **No checkpoint migration:** splitting `core` into `core_first`, `bridge_gqa`, and `core_second` changes checkpoint parameter names relative to single-core runs; these models are intended for fresh pretraining or explicit remapping.
- **Uniform loop count `k`:** in the current YAML configs, `core_first` and `core_second` share the same `max_loops` cap and ELR conditioning settings. Asymmetric loop schedules (`k1 != k2`) are left for future experiments.
