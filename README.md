# Helion

Modular, registry-driven PyTorch LLM pretraining stack (extensible to VLM) built with strict commercial permissive-license gating, pre-RMSNorm + QK-Norm + RoPE + DeepSeekMoE, config-driven metrics/TensorBoard, and Google Cloud GPU launching.

## Folder Tree

```text
configs/
  cloud/          gcp.yaml (placeholder GCE GPU launcher config)
  data/           license_policy.yaml, datasets/*.yaml (13), mixes/*.yaml (3)
  layers/         attention layer configs (GQA, MLA, SWA, RoPE)
  metrics/        pretrain.yaml (20 registered metrics, console vs TB flags)
  models/         helion_smoke.yaml, helion_proxy_100m.yaml, deepseek_v4_pro_moe.yaml
  tokenizer/      stage1_study.yaml, proxy_study.yaml, final.yaml, smoke_*.yaml
  training/       smoke.yaml (bf16 default)
docs/
  blog/           index.md + 5 plain-language engineering posts
  specs/          attention_layers.md, llm_pretrain.md
src/helion/
  cli/            train.py, tokenizer.py, cloud.py, run.py
  cloud/gcp/      gcp_config.py, gcloud_runner.py, gcs_sync.py, gcp_launcher.py
  core/           registry.py, builder.py, strict_model.py, errors/, interfaces/
  data/           datasets/, licensing/, loaders/, mixing/, preprocessing/, quality/, tokenization/
  evaluation/     validator.py, task_evaluator.py, gradient_flow_probe.py, tokenizer/
  logging_utils/  log_setup.py, metric_suite.py, console_logger.py, tensor_board_logger.py
  losses/         objectives/, regularizers/, composite/
  metrics/        quality/, diagnostics/, performance/
  nn/             layers/, blocks/, models/
  training/       train_config.py, adam_w_builder.py, warmup_cosine.py, checkpoint_manager.py, rng_state.py, step_runner.py, trainer.py
  visualization/  gradient_flow_plot.py, training_curves_plot.py, attention_map_plot.py
tests/            1-to-1 mirrored unit/integration tests + _held_out/
```

## End-to-End Data Flow

```mermaid
flowchart LR
    D["HF / Local Datasets"] --> L["LicensePolicy + LicenseFilter"]
    L --> T["BPE / SuperBPE Tokenizer (tail 256 specials)"]
    T --> P["TokenPacker (uint16 memmap + dedup/contamination)"]
    P --> DL["PackedTokenDataset + PretrainLoader"]
    DL --> M["HelionLM (Pre-RMSNorm + QK-Norm + RoPE + DeepSeekMoE + LM/MTP)"]
    M --> O["Losses + StepRunner (bf16 default)"]
    O --> E["MetricSuite (loguru train.log + TensorBoard + NVML) + Validator + Probes"]
    E --> C["CheckpointManager (step / latest / best_*.pt) + Plots"]
    C --> G["GcpLauncher (sync-before-stop -> GCS -> local)"]
```

## Quick Commands

```bash
# Lint, type-check, and run full test suite (visible + held-out)
.venv/bin/ruff check src tests
.venv/bin/mypy src
.venv/bin/pytest -q

# Stage 1 CPU tokenizer comparison (16k, 32k, 64k, 128k)
.venv/bin/helion-tokenizer study --config configs/tokenizer/stage1_study.yaml

# Local smoke pretraining and resume (bf16 on CUDA)
.venv/bin/helion-train --config configs/training/smoke.yaml --max-steps 50
.venv/bin/helion-train --config configs/training/smoke.yaml --resume outputs/runs/smoke/latest.pt --max-steps 80

# Google Cloud launcher dry-run (no credits spent)
.venv/bin/helion-cloud launch --config configs/cloud/gcp.yaml --dry-run
.venv/bin/helion-cloud stop --config configs/cloud/gcp.yaml --dry-run
```

## Adding a Registered Component

1. Create one class per file using exact `snake_case` matching the class name (e.g., `MyMetric` → `src/helion/metrics/quality/my_metric.py`).
2. Decorate it with the appropriate registry (`LAYERS`, `BLOCKS`, `MODELS`, `LOSSES`, `METRICS`, `DATASETS`, `LOADERS`, `TOKENIZERS`, `OPTIMIZERS`, `SCHEDULES`, `VISUALIZERS`, or `LAUNCHERS`).
3. Re-export it in the package `__init__.py` and reference it from a validated YAML config under `configs/`.
4. Keep files `<= 200` lines, functions `<= 40` lines, and add mirrored tests under `tests/<pkg>/test_<module>.py`.

## Documentation & Licenses
- Blog series: [docs/blog/index.md](docs/blog/index.md)
- Changelog: [CHANGELOG.md](CHANGELOG.md)
- Third-party dataset attributions: [NOTICE.md](NOTICE.md)
- Agent & commercial licensing rules: [AGENTS.md](AGENTS.md)
