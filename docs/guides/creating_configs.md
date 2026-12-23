# Creating Helion Configs (Section 9 Reference)

Every folder under `configs/` has an annotated **`example.yaml`** you can copy, rename, and edit. All model configs follow the **Section 9.3 Sequential Model Definition** format (`defaults`, `blocks`, `models.<name>.sequence`, `outputs`) — flat hyperparameter model configs are not allowed.

## Folder Map & Templates

| Folder | Template | Purpose |
| --- | --- | --- |
| `configs/layers/` | [`example.yaml`](../../configs/layers/example.yaml) | Leaf layer hyperparameters (`LAYERS`) |
| `configs/blocks/` | [`example.yaml`](../../configs/blocks/example.yaml) | Reusable block node graphs (`inputs`, `nodes`, `outputs`) |
| `configs/models/` | [`example.yaml`](../../configs/models/example.yaml) | Sequential model definitions (`defaults`, `blocks`, `models.<name>.sequence`) |
| `configs/losses/` | [`example.yaml`](../../configs/losses/example.yaml) | Loss nodes & `weighted_sum` combinations (`LOSSES`) |
| `configs/metrics/` | [`example.yaml`](../../configs/metrics/example.yaml) | Metric selection (`log_console` vs `log_tensorboard`, `METRICS`) |
| `configs/data/` | [`example.yaml`](../../configs/data/example.yaml) | Train & held-out validation cache paths and loaders |
| `configs/data/datasets/` | [`example.yaml`](../../configs/data/datasets/example.yaml) | Single commercial-permissive dataset entries (`DATASETS`) |
| `configs/data/mixes/` | [`example.yaml`](../../configs/data/mixes/example.yaml) | Domain weights + held-out validation mix |
| `configs/processing/` | [`example.yaml`](../../configs/processing/example.yaml) | Offline packing, dedup, and contamination checks (`PROCESSORS`) |
| `configs/training/` | [`example.yaml`](../../configs/training/example.yaml) | `bf16` default, `muon`/`adamw`, `warmup_cosine`, checkpointing |
| `configs/visualization/` | [`example.yaml`](../../configs/visualization/example.yaml) | Dataset-native checkpoint plots (`VISUALIZERS`) |
| `configs/logging/` | [`example.yaml`](../../configs/logging/example.yaml) | `loguru` level, rotation, integer retention, `train.log` |
| `configs/pipelines/` | [`example.yaml`](../../configs/pipelines/example.yaml) | Ordered execution stages (`generate` -> `visualize`) |
| `configs/recipes/` | [`example.yaml`](../../configs/recipes/example.yaml) | Single file combining every component for a run |
| `configs/cloud/` | [`example.yaml`](../../configs/cloud/example.yaml) | Google Colab / GCP launcher configs (`LAUNCHERS`) |
| `configs/tokenizer/` | [`example.yaml`](../../configs/tokenizer/example.yaml) | BPE / SuperBPE Stage 1 study & final training |

## Sequential Model Rules (`configs/models/*.yaml`)

1. **`defaults:`** holds shared values (e.g., `model_dim`, `vocab_size`) automatically filled into any node/op that accepts that parameter. Resolved configs saved with checkpoints show them filled in. (`vars:` with `${name}` also remains supported; undefined variables raise `ConfigSchemaError`.)
2. **`blocks:`** defines each repeated block once:
   - `type: transformer_layer` with **explicit** `norm_position: pre | post` (missing/invalid raises `ConfigSchemaError` — never guessed from `operation_order`), `operation_order` (e.g. `[norm, self_attn, norm, ffn]`), and `ops:`.
   - Set `eps` (on `rms_norm`/`output_norm`) and `theta` (inside `positional_encoding`) explicitly from code — no hardcoded values.
   - Repeated op names (e.g. `norm` twice) get separate weights at each position (`norm_0`, `norm_2`, ...).
   - `positional_encoding` belongs inside `self_attn`, never in `operation_order`.
   - Every item in `operation_order` must exist in `ops`, and every `ops` key must be used.
3. **Variant blocks** declare `base: <other_block>` and dotted `overrides:` (e.g. `ops.ffn:`). Circular `base` chains raise `CycleError`.
4. **`models.<name>.sequence:`** lists blocks in execution order:
   - Each block's primary input (`tokens`, or `hidden_states` for LM/MTP heads) connects automatically to the previous block's output.
   - Branch off an earlier block explicitly via `inputs: {tokens: norm.tokens}` (used by `mtp_head`).
   - Use `repeat: N` for stacks of identical blocks (separate weights unless `share_weights: true`).
   - Add `collect: [aux_loss]` on repeated MoE stacks to collect and stack per-layer outputs into shape `[L]` (`L = repeat`) instead of keeping only the last copy's output.
5. **Default precision:** keep `precision: bf16` in training configs.

## Block Graph Rules (`configs/blocks/*.yaml`)

- Never name a file in `configs/blocks/` after a registered Python block class (e.g. use `looped_core_block.yaml`, not `looped_core.yaml`), otherwise it shadows the registry lookup in `GraphValidator`.
- Always use explicit `add` layers for residuals — no implicit broadcasting or reshaping across nodes.

## Validating a New Config

```bash
# Validate all configs, types, and unit tests
.venv/bin/pytest -q tests/core/nodes/

# Dry-run a recipe (runs static load/build checks across all stages)
python -m helion.cli.run --config configs/recipes/pretrain_looped.yaml --dry-run

# Dry-run a cloud config without spending credits
helion-colab launch --config configs/cloud/example.yaml --dry-run
```
