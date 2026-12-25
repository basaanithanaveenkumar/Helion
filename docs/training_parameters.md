# Helion Training Parameters Reference (`TrainConfig`)

Every training run is configured by a validated YAML file mapped to [`TrainConfig`](../src/helion/training/engine/train_config.py) (`extra="forbid"`, `frozen=True` — typos and unknown keys fail immediately before training starts).

---

## Precision & Attention Kernels

| Parameter | Default | Options | What It Does |
| :--- | :--- | :--- | :--- |
| `precision` | `"bf16"` | `bf16`, `fp16`, `fp32` | Autocast compute precision. `bf16` is the default on Ampere+ GPUs (same exponent range as `fp32`, no `GradScaler` needed). |
| `pure_bf16` | `false` | `true`, `false` | When `true` (requires `precision: bf16`), casts model weights, gradients, and optimizer states directly to `bfloat16` (no `fp32` master copy). Cuts VRAM roughly in half — **used only on 1B / 12 GB GPUs** (`nano.yaml`). Keep `false` on A100/H100. |
| `flash_attention` | `null` | `auto`, `fa4`, `fa2`, `sdpa`, `off`, `null` | Overrides every attention layer's kernel backend at trainer startup. `null` keeps each layer's own model-YAML setting. `auto` picks **FA4** (Hopper/Blackwell SM90+) → **FA2** (Ampere SM80+ if `flash_attn` is installed) → **PyTorch SDPA** (bundled FlashAttention-2 kernel). `off` forces eager `Q @ K^T` math (slow, high VRAM; debugging only). |

> **RTX 3060 (SM86) note:** Even without the standalone `flash_attn` wheel installed, PyTorch 2.16's `sdpa` dispatches its **bundled FlashAttention-2 kernel** (`{'flash': True}`), running **5.09× faster / 8.9× less VRAM** than eager at `seq_len=4096` and unlocking `seq_len=8192`. See [outputs/benchmarks/fa_500step_report.md](../outputs/benchmarks/fa_500step_report.md).

---

## Optimizer & Learning Rate Schedule

| Parameter | Default | What It Does |
| :--- | :--- | :--- |
| `optimizer` | `null` | Registry dict selecting the optimizer (e.g., `type: muon` with `lr`, `momentum`, `nesterov`, `ns_steps`, `weight_decay`, `adamw_lr`). Falls back to `AdamW` when omitted. |
| `schedule` | `null` | Registry dict selecting the LR schedule (e.g., `type: warmup_cosine`, `warmup_fraction`, `min_lr_ratio`). Missing `base_lr`/`total_steps` default from `optimizer.lr`/`max_steps`. |
| `lr` | `1e-3` | Fallback peak learning rate when `optimizer` is omitted. |
| `min_lr_ratio` | `0.1` | Final cosine LR as a fraction of peak LR (`0.1` decays to 10% of peak). |
| `warmup_fraction` | `0.1` | Fraction of `max_steps` spent ramping LR linearly from 0 to peak. |
| `weight_decay` | `0.1` | Decoupled L2 weight decay applied to non-bias/norm parameters. |
| `grad_clip_norm` | `1.0` | Maximum global L2 gradient norm before clipping (`0.0` disables clipping). Prevents spike steps from blowing up weights. |

---

## Batch Size, Steps & Gradient Checkpointing

| Parameter | Default | What It Does |
| :--- | :--- | :--- |
| `max_steps` | `1000` | Total optimizer steps to run. Can be overridden at CLI via `--max-steps N`. |
| `batch_size` | `4` | Micro-batch size (sequences per GPU forward/backward). Use `1` at `seq_len=8192` on 12 GB GPUs. |
| `grad_accum_steps` | `1` | Number of micro-batches accumulated before each optimizer step. Effective batch = `batch_size × grad_accum_steps × seq_len` tokens. |
| `seq_len` | `8192` | Target sequence length in tokens. Note: packed memmap shards must match `seq_len` to actually change loaded batch width. |
| `use_gradient_checkpointing` | `false` | Saves only layer inputs during forward and recomputes internal activations during backward (`use_reentrant=False`). Propagates **recursively** to nested `GraphModule` blocks (`prelude`, `core`, `coda`). Essential for fitting `helion_1b` at `8K` on 12 GB. |
| `checkpoint_every_n_layers` | `1` | Checkpoints every `N`-th layer in stacks/loops (`idx % N == 0`). `1` = minimum VRAM (every layer); `2` = good speed/VRAM balance (~36% VRAM savings at `T=8192` for ~8–14% overhead). |
| `use_compile` | `false` | Enables `torch.compile` when `true`. Leave `false` for short smoke tests or dynamic shapes. |

---

## MoE, Regularization & Loop Losses

| Parameter | Default | What It Does |
| :--- | :--- | :--- |
| `router_bias_rate` | `0.001` | Update step size for auxiliary-loss-free MoE expert bias load balancing (`0.0` disables). |
| `moe_aux_coeff` | `0.001` | Weight multiplying the averaged MoE auxiliary balance loss. |
| `z_loss_coeff` | `0.0` | Weight for logit Z-loss (`mean((logsumexp(z))^2)` in `fp32`), keeping softmax normalizers near 1 at large scale. Typical values when enabled: `1e-5` to `1e-4`. |
| `ponder_loss_coeff` | `0.0` | Weight for adaptive-halting ponder regularization on looped models (`0.0` disables). |
| `ponder_prior_p` | `0.2` | Geometric prior halting probability for `PonderLoss`. |

---

## Diagnostics, Checkpointing & Data Paths

| Parameter | Default | What It Does |
| :--- | :--- | :--- |
| `strict_grad_flow` | `true` | Runs `GradientFlowProbe` on step 1 and raises `GradientFlowError` if any non-MoE trainable parameter has `grad=None`. Unrouted sparse MoE experts (`*.routed_experts.*`) legitimately receive zero tokens on a single batch and are logged in `unrouted_expert_params` instead of crashing. |
| `eval_every_steps` | `500` | Runs validation every `N` steps. |
| `save_every_steps` | `10000` | Writes a checkpoint every `N` steps (plus `latest.pt` and best-metric checkpoints). |
| `best_metrics` | `{val/next_token_error_rate: min, val/loss: min}` | Metric directions used by `CheckpointManager` to keep best checkpoints. |
| `seed` | `42` | Starting RNG seed for Python, NumPy, and PyTorch (CPU & GPU). Controls weight init, shuffling, and dropout reproducibility. Nothing special about `42` — change it to test run-to-run variance. |
| `output_dir` | `"outputs/runs/pretrain"` | Directory for `train.log`, TensorBoard events, and checkpoints. |
| `model_config` | `null` | Path to the model YAML (e.g., `configs/models/helion_1b.yaml`). |
| `train_cache_dir` | `"data/cache/tokens/train"` | Directory containing packed training `manifest.json` and shards. |
| `val_cache_dir` | `null` | Optional directory containing packed validation `manifest.json` and shards. |
| `tokenizer_path` | `"outputs/tokenizer_final/tokenizer.json"` | Frozen tokenizer loaded by `PretrainPreparer` (never retrained during pretraining). |
| `data_mix_config` | `"configs/data/mixes/pretrain.yaml"` | Data mixture YAML used if packing caches from scratch. |
| `auto_prepare_data` | `true` | Automatically packs missing token shards using the frozen tokenizer (raises if `tokenizer_path` is missing). |
| `metrics_config` | `"configs/metrics/pretrain.yaml"` | Selects registered `METRICS` and controls console vs TensorBoard logging. |
| `resume_from` | `null` | Checkpoint path to resume training from (overridable via `--resume`). |
| `task_evals` | `[]` | Optional downstream evaluation tasks to run after training. |
