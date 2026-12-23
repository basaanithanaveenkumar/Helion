# Lean bf16 Training, Config-Driven Metrics, Gradient Probes, and GCP Launch

## Why
Pretraining fails silently in dozens of ways: a broken backward graph, a slow DataLoader stall, an attention-logit spike, dead MoE experts, or losing hours of GPU progress on a preempted cloud VM. You want a trainer small enough to read in one sitting, observable enough to catch issues on step 1, and safe enough to download outputs before tearing down a cloud GPU.

## What
Helion delivers:
- A lean mixed-precision `Trainer` + `StepRunner` (`bf16` default, `fp16`, `fp32`; no FP8/FP4) with exact resume (`latest.pt`, `step_XXXXXXX.pt`, `best_*.pt`, `resolved_config.yaml`, `weights_only=True`-safe RNG state).
- A config-driven `MetricSuite` (`configs/metrics/pretrain.yaml`) backed by **20 registered metrics** in `METRICS`, explicitly routing each metric to console/`train.log` and/or TensorBoard.
- Background **NVML** GPU utilization polling (`GpuUtilization`) on a daemon thread so GPU logging never stalls training steps.
- `GradientFlowProbe` (raises `GradientFlowError` when `strict=True` and any trainable parameter has `grad=None`) plus three registered Matplotlib plots (`gradient_flow_plot`, `training_curves_plot`, `attention_map_plot`).
- `GcpLauncher` (`helion-cloud`) for Spot/on-demand Google Cloud GPU VMs with mandatory **sync-before-stop** artifact safety.

### Real RTX 3060 `bf16` Smoke Run & Resume Results
Command: `helion-train --config configs/training/smoke.yaml --max-steps 50`, followed by `--resume outputs/runs/smoke/latest.pt --max-steps 80` (`helion_smoke.yaml`, `seq_len=256`, `batch_size=4`, `grad_accum_steps=2`, local synthetic packed cache, NVIDIA GeForce RTX 3060 12 GB):

| Step | Train Bits/Byte | Grad Norm | Non-Finite | Tokens/Sec | Peak VRAM (MB) | Val Loss | Val Perplexity | Val Error Rate |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 3.02194 | 1.51225 | 0 | 11,359.6 | 726.08 | — | — | — |
| 20 | 1.11537 | 1.15130 | 0 | 18,189.5 | 726.08 | — | — | — |
| 30 | 0.64637 | 0.58016 | 0 | 18,156.5 | 726.08 | — | — | — |
| 40 | 0.46872 | 0.43090 | 0 | 18,344.0 | 726.08 | — | — | — |
| 50 | 0.46297 | 0.35889 | 0 | 18,719.4 | 726.08 | 1.13806 | 3.12071 | 0.33705 |
| 60 *(resumed)* | 0.39204 | 0.30581 | 0 | 11,493.5 | 726.18 | — | — | — |
| 70 *(resumed)* | 0.37687 | 0.32302 | 0 | 17,120.0 | 726.18 | — | — | — |
| 80 *(resumed)* | 0.38178 | 0.31428 | 0 | 16,374.7 | 726.18 | 0.96219 | 2.61743 | 0.28130 |

*Notice:* Resuming from `latest.pt` started cleanly at **step 50**, kept peak VRAM flat at **726.2 MB**, logged **0 non-finite events**, and lowered validation loss from `1.138` to `0.962` (with per-domain validation tracking: code `0.882`, english `0.954`, math `1.418` at step 80).

## Ideas from Scratch

### 1. Why Mixed Precision Defaults to `bf16`
**Brain Floating Point 16 (`bf16`)** uses the same exponent range as `fp32`, so values rarely overflow or underflow—meaning you get faster Tensor Core math and half the activation memory *without* needing a loss scaler. `fp16` (with `GradScaler`) and `fp32` stay selectable in YAML (`precision: bf16 | fp16 | fp32`).

### 2. Config-Driven Metrics (Console vs TensorBoard)
Printing 20 numbers every step buries warnings. `configs/metrics/pretrain.yaml` registers every metric and explicitly marks `log_console` vs `log_tensorboard`:
- **Quality (5):** `bits_per_byte` *(console+TB)*, `perplexity`, `next_token_error_rate`, `domain_loss`, `mtp_offset_loss`.
- **Diagnostics (9):** `gradient_norm` *(console+TB)*, `non_finite_count` *(console+TB)*, `update_to_weight_ratio`, `learning_rate`, `loss_spike`, `attention_logit_max`, `activation_stats`, `expert_load`, `domain_mix`.
- **Performance (6):** `throughput` *(console+TB)*, `peak_memory` *(console+TB)*, `data_loader_wait`, `tokens_seen`, `estimated_flops`, `gpu_utilization` (daemon **NVML** thread; no-op without GPU).

### 3. Checkpointing & Sync-Before-Stop GCP Safety
`CheckpointManager` writes atomic temp-file checkpoints every `save_every_steps` (default `10,000`), updates `latest.pt` and `resolved_config.yaml`, and saves `best_<metric>.pt` whenever a tracked validation metric improves (`val/next_token_error_rate`, `val/loss`, per-domain losses). NumPy RNG state is serialized as pure Python lists so PyTorch 2.6+ `weights_only=True` loading works without unsafe pickle globals.

```mermaid
flowchart LR
    L["helion-cloud launch"] --> C["gcloud compute instances create (Spot/On-Demand)"]
    C --> T["gcloud compute ssh (helion-train, streaming output)"]
    T -->|Finish or SIGINT/SIGTERM| P1["1. Push outputs/runs -> GCS"]
    P1 --> P2["2. Pull GCS -> local outputs/runs"]
    P2 -->|Only if sync succeeded| D["3. Delete or stop VM"]
```
*Notice:* On `stop` or `SIGINT`/`SIGTERM`, the signal handler only raises `KeyboardInterrupt` (no re-entrant I/O). Cleanup runs `sync()` first and **refuses to delete or stop the VM** if syncing raises `CloudToolError`, protecting your checkpoints and logs.

## Limitations & Open Work
- No live GCP VM was launched (to avoid spending cloud credits); `helion-cloud` is verified via `--dry-run` and mocked subprocess tests.
- Google Colab launching is deferred out of scope per project plan.
- `TrainConfig.use_compile` and `TrainConfig.task_evals` are validated in config; automatic `torch.compile` and `lm-eval` checkpoint triggers are not yet wired inside `Trainer`.
- `EstimatedFlops` currently uses total trainable parameters rather than sparse MoE active parameters per token.
