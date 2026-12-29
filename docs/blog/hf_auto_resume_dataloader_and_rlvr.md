# Crash-Proof Resuming, Organized Runs & Dory2.0 RLVR Building Blocks

## Why

Long pretraining runs on rented GPUs (Colab A100, H200, RTX PRO 6000) get interrupted constantly. Before these changes, resuming cleanly required remembering where the checkpoint lived, where the data stream had stopped, and which TensorBoard file belonged to the latest attempt. Meanwhile, the repository had no modular building blocks for Dory2.0-style Reinforcement Learning with Verifiable Rewards (RLVR) after pretraining.

## What

Across **PRs #93, #94, #95, and #96**, Helion standardized four operational pieces and added a modular `src/helion/rl/` package:

1. **Dataloader sidecar (`dataloader_state.json`)** saved atomically next to `latest.pt` and pushed to Hugging Face (`HfSyncConfig.allow_patterns`).
2. **One-flag Hugging Face auto-resume** (`--resume-from-hf`, `--init-from`, `--new-param-warmup-steps`) via `HfCheckpointPuller`, enabled on all 8B looped configs.
3. **Timestamped TensorBoard continuation** inside a single `<output_dir>/tb/` folder (`_latest_<YYYYMMDD_HHMMSS>` + `purge_step=start_step`).
4. **Stage-prefixed outputs & Colab A100 setup:** all 27 pretrain configs moved under `outputs/runs/pretrain/<name>`, root `colab.ipynb` moved to `notebooks/colab.ipynb` (A100 FlashAttention-2 + `k1.yaml`), and `uv.lock` committed.
5. **Dory2.0 RLVR/GRPO package (`src/helion/rl/`):** `GrpoConfig`, `LoopSplitSampler` (`4:1:1:1`), `DifficultyCurriculum`, `ExactMatchReward`, `GrpoLoss`, and `RlvrStep`.

Verification: `ruff check src tests` clean, **`1,084 passed, 17 deselected`** on CPU pytest.

---

## 1. How Resuming Now Works End to End

```mermaid
flowchart TD
    START["helion-train --config k1.yaml --resume-from-hf"] --> PULL["HfCheckpointPuller\npulls latest.pt, dataloader_state.json, tb/"]
    PULL --> MODE{"new_param_warmup_steps > 0?"}
    MODE -- "Yes" --> INIT["PartialCheckpointLoader (init_from)\n+ NewParamWarmupScheduler"]
    MODE -- "No" --> RESUME["Strict Trainer._restore (resume_from)\n+ DataloaderStateStore"]
    INIT --> TB["TensorBoardLogger\n<output_dir>/tb/*_latest_<timestamp>\npurge_step=start_step"]
    RESUME --> TB
    TB --> SAVE["Every checkpoint:\nlatest.pt + dataloader_state.json + HF sync"]
```

*Caption: A fresh pod pulls its previous state from Hugging Face, restores the exact model and dataloader cursor, and continues plotting into the same TensorBoard directory without splitting curves.*

### Why a sidecar `dataloader_state.json`?

Every checkpoint already embeds `loader` state, but inspecting a multi-gigabyte `.pt` file just to check which step and dataset phase it belongs to is slow. `DataloaderStateStore` writes a small, readable JSON file next to `latest.pt`:

- `latest_checkpoint`: `"latest.pt"`
- `latest_step`: optimizer step pointer
- `epoch` & `loader_step`: readable cursor
- `phase`: `"phase1"` or `"phase2"`
- `loader_state`: full raw dict (preserving both `PretrainLoader`'s `offset` and `RollingBatchLoader`'s `step` + `producer_state`)

### TensorBoard in one folder

On each start, `TensorBoardLogger` drops `_latest_` from any previous event file in `<output_dir>/tb/`, writes the new run with `_latest_<YYYYMMDD_HHMMSS>`, and passes `purge_step=start_step` on resume. You always get one continuous curve per metric in TensorBoard, and you can tell at a glance which event file is newest.

## 2. Stage-Prefixed Outputs & Colab A100

- All 27 pretrain configs now write to `outputs/runs/pretrain/<name>`. Because `HfRunSyncer` and `HfCheckpointPuller` use `output_dir.name`, remote Hugging Face folder names stay unchanged and existing runs remain resumable.
- [notebooks/colab.ipynb](../../notebooks/colab.ipynb) targets **Colab A100 (Ampere SM80)**, installs `uv` and **FlashAttention-2** (`flash-attn>=2.7`), optionally loads `HF_TOKEN` from Colab Secrets, and launches `k1.yaml --resume-from-hf`.
- `uv.lock` is now tracked in git so every machine resolves the same dependency versions.

## 3. Dory2.0 RLVR / GRPO Building Blocks (`src/helion/rl/`)

Group Relative Policy Optimization (GRPO) scores a group of `G` candidate answers to the same prompt using a verifiable reward, normalizes rewards inside the group (`(r - mean) / (std + eps)`), and updates the policy with a clipped ratio objective plus an optional reference Kullback-Leibler (KL) penalty.

The new package splits this into one class per file:

| Module | Role |
| --- | --- |
| `GrpoConfig` | Validated config with Dory2.0 default loop split `{4: 4, 3: 1, 2: 1, 1: 1}` |
| `LoopSplitSampler` | Draws loop counts in exact `4:1:1:1` proportions (`k=4,3,2,1`) |
| `DifficultyCurriculum` | Exponential moving average (EMA) pass-rate filter keeping frontier problems |
| `ExactMatchReward` | Whitespace-normalized verifiable reward (`1.0` / `0.0`) |
| `GrpoLoss` | Group-normalized clipped surrogate + optional Schulman k3 KL |
| `RlvrStep` | Single-step executor combining sampler, loss, and curriculum |

## Limits & What Is Still Open

- **No `helion-rl` CLI or online rollout loop yet:** `src/helion/rl/` provides the tested building blocks, not a full distributed rollout trainer.
- **Unverified on Colab A100:** the notebook JSON is validated, but an end-to-end A100 FlashAttention-2 training run has not been executed from this environment.
- **7 oversized source files** remain pending a `docs/refactor_map.md` approval before splitting.
