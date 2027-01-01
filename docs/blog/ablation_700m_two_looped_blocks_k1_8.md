# 500-Step RTX 3060 Ablation: Single-Core ELR vs Two-Looped Blocks (`helion_700m`, `k = 1..8`)

## Why

In Blog #42, Helion introduced the **2 Looped Blocks** architecture across all six model scales (`700M` through `8B`), splitting a single recurrent **Execution-Length-Robust (ELR)** core into two separate looped cores (`core_first` and `core_second`) separated by one **unlooped** causal **Grouped-Query Attention (GQA)** bridge (`bridge_gqa`). On `helion_700m`, the central GQA layer of the original 9-layer core becomes that unlooped bridge, so total unique transformer layers stay at **`17`**.

That architecture looked clean in CPU structural checks, but before scaling up to multi-billion-parameter runs we needed an apples-to-apples **GPU measurement** comparing both models with identical optimizer, schedule, seed, data order, and `k = 1..8` loop sampling on a single `12 GB` RTX 3060.

## What

We ran two matched **`500`-step** pretraining runs (`2,048,000` training tokens, `0` repetition, `batch_size = 1`, `grad_accum_steps = 2`, `seq_len = 2048`, `pure_bf16 = true`, `muon_8bit` with `use_kahan = true`, `fused_linear_ce = true`, `checkpoint_every_n_layers = 1`, `k = 1..8` with `ensure_these_k_everystep: [1]`, `depth_lr_scaling: inv_sqrt_k`, `seed = 42`) on an **RTX 3060 (`12 GB`)**:

- **Headline step-500 result (`val/k2`, default `loop = 2`):** `two_looped_blocks` (`724.91M` params) finished at **`val/loss = 6.75541`** (**`858.69` PPL**, **`2.32877` BPB**) vs **`6.74789`** (**`852.26` PPL**, **`2.32618` BPB**) for `baseline_single_core` (`724.38M` params) — trailing by **`+0.00752` nats** (**`+0.75%` PPL**, **`+0.00259` BPB**).
- **Depth curve (`k = 1..8` at step 500):** both models stayed completely flat across every loop depth (`6.74728`–`6.74799` nats, `0.00071` spread for baseline; `6.75532`–`6.75589` nats, `0.00057` spread for two-looped), because `500` steps (`2.048M` tokens) is far too short for deeper recurrence to separate from `k = 1`.
- **Memory & numerical health:** both runs finished cleanly with **`non_finite_count = 0`**; `two_looped_blocks` used **`+528,896` params (`+0.073%`)** and **`9,475.8 MB` PyTorch peak allocated VRAM** (`11,111 / 12,288 MiB` in `nvidia-smi`, `798 MiB` free) vs **`10,381 MiB` steady-state `nvidia-smi`** on baseline.
- **Bonus bug caught & fixed:** Run 1 hit a pre-existing `IndexError` in `StepRunner._agg_layer_scalars()` at step `500` when mixed-depth microbatches (`k = 8` and `k = 1`) emitted different layer counts. We fixed both `_agg_layer_scalars` and `_agg_expert_loads` with a regression test in `tests/training/engine/test_step_runner.py`, resumed Run 1 cleanly from `step_0000499.pt` (`315 / 315` keys), and protected longer 7B RTX PRO 6000 runs from the same crash.

![Helion 700M Single-Core vs Two-Looped Blocks Ablation Curves](assets/ablation_700m_two_looped_blocks_k1_8_curves.png)

*What to notice: top-left and top-right show `val/loss` and `val/bits_per_byte` tracking closely from step `100` to `500` (`+0.0343` gap narrowing to `+0.0075` nats). Bottom-left plots pre-resume `train/loss_ce` (`steps 25..475`) so the resumed single-step batch spike is not misleadingly mixed in. Bottom-right zooms into step-500 `val/k/loss` across `k = 1..8`, showing both curves flat within less than `0.001` nats at this early token budget.*

---

## Concepts from Scratch (Beginner Guide)

Think of a looped transformer like proofreading a draft essay:

- **Single-core ELR (`baseline_single_core`):** you read the intro (`prelude`, 4 layers), run **one** 9-layer proofreading desk (`core`) `k` times, then polish the conclusion (`coda`, 4 layers).
- **Two-looped blocks (`two_looped_blocks`):** you read the intro (`prelude`, 4 layers), run a 4-layer desk (`core_first`) `k` times, pass the draft once across a dedicated **bridge desk** (`bridge_gqa`, 1 unlooped layer), run a second 4-layer desk (`core_second`) `k` times, then finish with the `coda` (4 layers).

```mermaid
flowchart LR
    A["Single-Core ELR (724.4M) — embed -> prelude (4L) -> core (9L x k) -> coda (4L) -> lm_head"]
    B["Two-Looped Blocks (724.9M) — embed -> prelude (4L) -> core_first (4L x k) -> bridge_gqa (1L) -> core_second (4L x k) -> coda (4L) -> lm_head"]
```

*Acronyms expanded:*

- **ELR (Execution-Length-Robust):** conditioning every loop iteration on its current loop index and total depth `k` so the same weights work across `k = 1..8`.
- **GQA (Grouped-Query Attention):** attention where multiple query heads share fewer key/value heads, shrinking Key-Value (KV) memory while keeping full causal context.
- **SWA (Sliding Window Attention):** causal attention limited to the most recent `1024` or `2048` tokens.
- **CE (Cross-Entropy):** next-token prediction loss in nats (lower is better).
- **PPL (Perplexity):** `exp(CE)`, interpretable as effective branching factor per token (lower is better).
- **BPB (Bits-Per-Byte):** `CE / (ln(2) * bytes_per_token)`, a tokenizer-independent compression metric (lower is better).
- **VRAM (Video Random-Access Memory):** GPU memory; an RTX 3060 has `12,288 MiB` (`~11.63 GiB` usable in PyTorch).
- **Kahan summation (`use_kahan: true`):** keeps a small residual buffer so tiny `bfloat16` (`bf16`) weight updates are not rounded away when running `pure_bf16: true` without `fp32` master weights.

---

## Matched Experimental Setup

Both YAML configs under `configs/training/pretrain/two_looped_blocks/ablation_700m/` match on every field except `model_config` / `stages.pretrain.model` and `output_dir` / `output_root` (verified by `tests/training/engine/test_two_looped_ablation_configs.py`):

| Setting | Value (Both Runs) |
| :--- | :--- |
| Model tier & family | `helion_700m` dense ELR (`vocab_size = 65536`, `d_model = 2048`, tied embeddings) |
| Steps & tokens | `max_steps = 500`, `batch_size = 1`, `grad_accum_steps = 2`, `seq_len = 2048` (`2,048,000` tokens) |
| Precision & optimizer | `precision = bf16`, `pure_bf16 = true`, `muon_8bit` (`lr = 0.005`, `adamw_lr = 0.0002`, `use_kahan = true`, `ns_steps = 5`, `block_size = 256`) |
| Schedule | `warmup_cosine` (`warmup_steps = 50`, `min_lr_ratio = 0.1`), `depth_lr_scaling = inv_sqrt_k` |
| Loop sampling | `use_mixed_depth_loops = true`, `mixed_depth_loop_choices = [2, 4, 6, 8]`, `ensure_these_k_everystep = [1]` |
| Memory & loss | `fused_linear_ce = true`, `use_gradient_checkpointing = true`, `checkpoint_every_n_layers = 1`, `z_loss_coeff = 0.0` |
| Eval & checkpoints | `eval_every_steps = 100` (`evaluate_all_loops` over `k = 1..8`), `save_every_steps = 500`, `seed = 42`, `hf_sync.enabled = false` |
| Offline caches | `outputs/ablations/two_looped_700m_k1_8/_cache_2k/{train,val}` (sliced from `data/cache/tokens/pretrain_{train,val}_4k`) |

### Architecture Summary

| Variant | Config | Unique Params | Layers / `effective_depth` (`k = 2`) | Delta Params |
| :--- | :--- | ---: | :---: | ---: |
| `baseline_single_core` | `configs/models/helion_700m/dense_looped_k1_8.yaml` | `724,384,512` | `17 / 26` (`4 + 9x2 + 4`) | baseline |
| `two_looped_blocks` | `configs/models/two_looped_blocks/helion_700m/dense_two_looped_k1_8.yaml` | `724,913,408` | `17 / 25` (`4 + 4x2 + 1 + 4x2 + 4`) | `+528,896` (`+0.073%`) |

The extra `528,896` parameters come from giving `core_first` and `core_second` their own ELR loop conditioning and low-rank modulation projections instead of sharing one `core` conditioner.

---

## Measured RTX 3060 Results

### Validation & Pre-Resume Training Trajectory (`val/k2` default)

| Step | Baseline `train/loss_ce` | Two-Looped `train/loss_ce` | Baseline `val/loss` | Two-Looped `val/loss` | Gap (2L - Base) | Baseline PPL | Two-Looped PPL | Baseline BPB | Two-Looped BPB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `100` | `5.34250` | `5.44945` | **`7.69647`** | `7.73077` | `+0.03430` | **`2,200.58`** | `2,277.36` | **`2.65318`** | `2.66501` |
| `200` | `5.34958` | `5.36620` | **`7.19404`** | `7.21684` | `+0.02280` | **`1,331.47`** | `1,362.17` | **`2.47998`** | `2.48784` |
| `300` | `4.93592` | **`4.93451`** | **`6.96895`** | `6.97096` | `+0.00201` | **`1,063.11`** | `1,065.24` | **`2.40239`** | `2.40308` |
| `400` | `4.43401` | `4.43806` | **`6.82112`** | `6.82816` | `+0.00704` | **`917.01`** | `923.49` | **`2.35142`** | `2.35385` |
| `475` | **`4.17937`** | `4.18623` | — | — | — | — | — | — | — |
| `500` | `6.50714` *(resumed)* | `4.43624` | **`6.74789`** | `6.75541` | `+0.00752` | **`852.26`** | `858.69` | **`2.32618`** | `2.32877` |

*(Step `500` baseline `train/loss_ce = 6.50714` reflects the single-step `k = 4` microbatch after resuming from `step_0000499.pt`; both runs evaluated the exact same 162 held-out validation windows across `k = 1..8`.)*

### Step-500 Validation Loss Across Loop Depths (`k = 1..8`)

| Loop Depth `k` | Baseline `val/k/loss` | Baseline PPL | Baseline BPB | Two-Looped `val/k/loss` | Two-Looped PPL | Two-Looped BPB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `k = 1` | **`6.74728`** | **`851.741`** | **`2.32597`** | `6.75537` | `858.657` | `2.32876` |
| `k = 2` | `6.74789` | `852.260` | `2.32618` | `6.75541` | `858.689` | `2.32877` |
| `k = 3` | `6.74766` | `852.064` | `2.32610` | **`6.75532`** | **`858.613`** | **`2.32874`** |
| `k = 4` | `6.74799` | `852.345` | `2.32621` | `6.75564` | `858.890` | `2.32885` |
| `k = 5` | `6.74753` | `851.949` | `2.32605` | `6.75552` | `858.785` | `2.32881` |
| `k = 6` | `6.74794` | `852.305` | `2.32620` | `6.75589` | `859.104` | `2.32894` |
| `k = 7` | `6.74773` | `852.125` | `2.32613` | `6.75556` | `858.823` | `2.32882` |
| `k = 8` | `6.74783` | `852.207` | `2.32616` | `6.75584` | `859.065` | `2.32892` |
| Spread (`max - min`) | `0.00071` | `0.604` | `0.00024` | `0.00057` | `0.491` | `0.00020` |

### Step-500 Domain & Context-Position Breakdown (`val/k2`)

| Metric | Baseline (`724.4M`) | Two-Looped (`724.9M`) | Delta (2L - Base) |
| :--- | ---: | ---: | ---: |
| `val/domain_loss/code` (`PPL`) | **`6.66546`** (`784.82`) | `6.67251` (`790.38`) | `+0.00705` |
| `val/domain_loss/english` (`PPL`) | **`6.95945`** (`1,053.05`) | `6.96780` (`1,061.88`) | `+0.00835` |
| `val/domain_loss/math` (`PPL`) | **`6.45985`** (`638.97`) | `6.46642` (`643.18`) | `+0.00657` |
| `val/pos_loss/0_512` | **`6.78099`** | `6.78858` | `+0.00759` |
| `val/pos_loss/512_2k` | **`6.73686`** | `6.74435` | `+0.00749` |

### Memory, Throughput & Stability

| Metric | Baseline (`724.4M`) | Two-Looped (`724.9M`) | Notes |
| :--- | ---: | ---: | :--- |
| `peak_memory_mb` (`train.log`) | `8,171.57` *(resumed 1-step)* | `9,475.80` | Baseline resumed 1 step at `k = 4` |
| Steady-state `nvidia-smi` VRAM | `10,381 / 12,288 MiB` | `11,111 / 12,288 MiB` (`798 MiB` free) | Two-looped adds a second ELR checkpoint boundary |
| `throughput/tokens_per_sec` (`train.log`) | `367.457` *(resumed 1-step)* | `781.475` (`2,813,310 tok/GPU-h`) | Baseline pre-resume steady state: `~5.3 s/step` |
| `gradient_norm/total` (`step 500`) | `3.875` | `8.03812` | Finite & clipped cleanly |
| `non_finite_count` | **`0`** | **`0`** | Zero NaN/Inf across all 500 steps |

---

## Mixed-Depth Diagnostic Bug Caught & Fixed

At step `500` of Run 1, `StepRunner._agg_layer_scalars()` crashed with `IndexError` because `diag` steps (`step == 1` and `step % 250 == 0`) combined two mixed-depth microbatches (`grad_accum_steps = 2`): e.g., `k = 8` emitted more per-layer scalar entries than `k = 1`, so indexing every sequence up to the longer sequence's length failed on the shorter microbatch.

We applied a minimal fix in `src/helion/training/engine/step_runner.py` to both `_agg_layer_scalars` and `_agg_expert_loads`, aggregating up to `max(len(s) for s in seqs)` and guarding with `if i < len(s)`. A parameterized regression test (`test_step_runner_agg_handles_mixed_depth_diagnostic_lengths` with `long_first in [True, False]`) was added to `tests/training/engine/test_step_runner.py`. Resuming Run 1 from `step_0000499.pt` (`315 / 315` matched keys) completed step `500` cleanly, and Run 2 passed both step `250` and step `500` diagnostic steps without error.

---

## Reproducing the `_cache_2k` Offline Slice

Because `data/cache/tokens/pretrain_mini_train` is `root:root` read-only with evicted shards `0..4`, and `.venv` lacked standalone `flash-attn` (causing `seq_len = 4096` to OOM at step `4`), both configs point to a gitignored deterministic slice under `outputs/ablations/two_looped_700m_k1_8/_cache_2k/{train,val}` built directly from `data/cache/tokens/pretrain_{train,val}_4k` (zero streaming, zero re-tokenization):

```python
import hashlib, json
from pathlib import Path
import numpy as np

def slice_4k_to_2k(src_dir: Path, dst_dir: Path, target_seq_len: int = 2048) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((src_dir / "manifest.json").read_text(encoding="utf-8"))
    src_seq, pad_id = int(manifest["seq_len"]), int(manifest["pad_id"])
    np_dtype = np.dtype(str(manifest["dtype"]))
    inv_domain = {int(v): str(k) for k, v in manifest["domain_map"].items()}
    per_dom_tok = {k: 0 for k in manifest["domain_map"]}
    per_dom_bytes = {k: 0 for k in manifest["domain_map"]}
    out_bins, out_metas = [], []
    # pretrain_{train,val}_4k stores parent 8K num_bytes in both 4K halves; normalize to manifest sum.
    meta_all = np.concatenate([np.load(src_dir / e["meta_file"]) for e in manifest["shards"]], axis=0)
    scale = sum(manifest["per_domain_bytes"].values()) / float(meta_all[:, 1].sum())
    for entry in manifest["shards"]:
        n_win = int(entry["num_windows"])
        mm = np.memmap(src_dir / entry["bin_file"], dtype=np_dtype, mode="r", shape=(n_win, src_seq + 1))
        meta = np.load(src_dir / entry["meta_file"])
        for i in range(n_win):
            w = np.asarray(mm[i], dtype=np_dtype)
            w1, w2 = w[: target_seq_len + 1], w[target_seq_len : src_seq + 1]
            dom_id = int(meta[i, 0])
            total_bytes = int(round(int(meta[i, 1]) * scale))
            n1, n2 = int(np.sum(w1[1:] != pad_id)), int(np.sum(w2[1:] != pad_id))
            b1 = int(round(total_bytes * (n1 / (n1 + n2)))) if (n1 + n2) > 0 else 0
            b2 = total_bytes - b1
            out_bins.extend([w1, w2])
            out_metas.extend([np.array([dom_id, b1], dtype=meta.dtype), np.array([dom_id, b2], dtype=meta.dtype)])
            per_dom_tok[inv_domain[dom_id]] += n1 + n2
            per_dom_bytes[inv_domain[dom_id]] += b1 + b2
    bin_arr = np.stack(out_bins, axis=0).astype(np_dtype, copy=False)
    meta_arr = np.stack(out_metas, axis=0)
    bin_path, meta_path = dst_dir / "shard_00000.bin", dst_dir / "shard_00000.meta.npy"
    bin_arr.tofile(bin_path)
    np.save(meta_path, meta_arr)
    out_manifest = {
        **manifest, "cache_key": f"{manifest['cache_key']}_2k", "seq_len": target_seq_len,
        "num_windows": int(bin_arr.shape[0]), "per_domain_tokens": per_dom_tok,
        "per_domain_bytes": per_dom_bytes,
        "shards": [{"bin_file": "shard_00000.bin", "meta_file": "shard_00000.meta.npy",
                    "num_windows": int(bin_arr.shape[0]),
                    "bin_sha256": hashlib.sha256(bin_path.read_bytes()).hexdigest(),
                    "meta_sha256": hashlib.sha256(meta_path.read_bytes()).hexdigest()}],
    }
    (dst_dir / "manifest.json").write_text(json.dumps(out_manifest, indent=2), encoding="utf-8")

base = Path("outputs/ablations/two_looped_700m_k1_8/_cache_2k")
slice_4k_to_2k(Path("data/cache/tokens/pretrain_train_4k"), base / "train", 2048)
slice_4k_to_2k(Path("data/cache/tokens/pretrain_val_4k"), base / "val", 2048)
```

Resulting cache totals:

- `train`: `2,142` windows × `2049` `uint16`, `sum_bytes = 13,621,162` (source manifest: `13,621,203`).
- `val`: `162` windows × `2049` `uint16`, `sum_bytes = 1,388,495` (source manifest: `1,388,496`).

Then launch both runs sequentially on GPU 0:

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$PWD/src" .venv/bin/python -m helion.cli.train \
  --config configs/training/pretrain/two_looped_blocks/ablation_700m/baseline_single_core_k1_8_500.yaml
CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$PWD/src" .venv/bin/python -m helion.cli.train \
  --config configs/training/pretrain/two_looped_blocks/ablation_700m/two_looped_blocks_k1_8_500.yaml
```

---

## Honest Limits & Failure Log

- **Short horizon leaves `k = 1..8` indistinguishable:** at `500` steps (`2.048M` tokens, `< 0.1%` of Chinchilla), both models show almost flat loss across `k = 1..8` (`0.00071` and `0.00057` nat spreads). `two_looped_blocks` closes most of its early step-100 gap (`+0.03430` -> `+0.00752` nats), so **a longer non-repeating run** (multi-billion tokens with standalone FlashAttention-2 on a larger GPU) is needed to test whether the dedicated `bridge_gqa` eventually outperforms single-core ELR.
- **Initial `seq_len = 4096` OOM:** our first launch used `seq_len = 4096` with `pure_bf16 = false` in `.venv` (which lacks standalone `flash-attn`, forcing `swa_1024` and `swa_2048` onto non-flash SDPA). It hit CUDA OOM at **step `4`** (`11.57 / 11.63 GiB`, `11.28 GiB` allocated). Switching to `seq_len = 2048` + `pure_bf16 = true` + `use_kahan = true` let both runs complete cleanly.
- **Pre-existing `meta.npy` byte-duplication bug in `pretrain_{train,val}_4k` (left untouched):** `shard_00000.meta.npy` repeats each parent 8K window's `num_bytes` in both 4K halves (`27.17M` vs manifest `13.62M` train; `2.71M` vs `1.39M` val), which would silently halve reported `val/bits_per_byte`. Our derived `_cache_2k` scaled `num_bytes` by `manifest_bytes / meta_sum_bytes` (`0.501375` train, `0.511543` val).
- **Resumed baseline step-500 system metrics:** because Run 1 resumed from `step_0000499.pt` to finish step `500` after the `StepRunner` fix, its logged `peak_memory_mb = 8,171.57`, `throughput/tokens_per_sec = 367.457`, and `train/loss_ce = 6.50714` reflect that 1-step resumed process, not the 499-step steady state (`10,381 MiB` `nvidia-smi`, `~5.3 s/step`).
- **Aborted initial Hugging Face sync:** `TrainConfig` defaults `hf_sync.enabled: true`. Our very first aborted attempt uploaded `full_config.yaml` to `basaanithanaveenkumar/helion (baseline_single_core)` before we killed the mid-upload job (`0/5` commit) and explicitly set `hf_sync: {enabled: false}` in both configs.
- **Single seed & one effective layer fewer:** `two_looped_blocks` runs `effective_depth = 25` (`4 + 4x2 + 1 + 4x2 + 4`) at `k = 2` vs `26` (`4 + 9x2 + 4`) for `baseline_single_core`, and we only ran `seed = 42`. No claim of statistical superiority is made.
