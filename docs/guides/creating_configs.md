# Creating & Overriding Helion Configs (Section 9)

Helion keeps every component definition in its own folder under `configs/` and combines them **only** in `configs/recipes/`:

| Folder | Purpose |
| --- | --- |
| `configs/layers/` | Leaf registered PyTorch layers (`add`, `rms_norm`, `rotary_embedding`, `grouped_query_attention`, ...) |
| `configs/blocks/` | Reusable node graphs built from layers/blocks (`dense_decoder_block`, `moe_decoder_block`) |
| `configs/models/` | Full model node graphs built from blocks + optional `direct_layers` (`deepseek_v4_pro_moe`) |
| `configs/losses/` | Loss graphs with `weighted_sum` applying weights once |
| `configs/metrics/` | Registered `METRICS` with explicit `log_console` / `log_tensorboard` flags |
| `configs/data/` | License policy, dataset YAMLs, mixtures, and explicit `train` + `validation` split config |
| `configs/processing/` | Offline tokenizer & token-packing settings (producing train + validation caches) |
| `configs/training/` | Precision (`bf16` default), `optimizer` (`muon` / `adamw`), `schedule`, `use_gradient_checkpointing`, checkpoints |
| `configs/visualization/` | Registered checkpoint plots |
| `configs/logging/` | `loguru` level, rotation, retention, and filename (`train.log`) |
| `configs/pipelines/` | Stage execution order (`generate -> preprocess -> pretrain -> evaluate -> visualize`) |
| `configs/recipes/` | Single place combining all sections (`pretrain.yaml`, `example_custom.yaml`) |

## Creating a New Variant Recipe
Copy [configs/recipes/example_custom.yaml](../../configs/recipes/example_custom.yaml) and override only what differs:

```yaml
base: pretrain.yaml
overrides:
  seed: 7
  output_root: outputs/experiments
  stages.pretrain.training: pretrain
```

Then validate and run it with:
```bash
python -m helion.cli.run --config configs/recipes/my_experiment.yaml
```

## Switching Optimizers (Muon vs AdamW)
In `configs/training/pretrain.yaml`, swap `optimizer.type` between `muon` (default) and `adamw`:
```yaml
optimizer:
  type: adamw
  lr: 0.0003
  weight_decay: 0.1
```

## Enabling Gradient Checkpointing
Set `use_gradient_checkpointing: true` (and `checkpoint_every_n_layers: 1`) in `configs/training/pretrain.yaml` or per node in `configs/models/*.yaml`.
