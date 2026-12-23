# Helion

Modular, registry-driven PyTorch layers for Helion LLM and VLM models.

## Folder Tree

```text
configs/
  layers/
    rotary_embedding.yaml
    grouped_query_attention.yaml
    multi_head_latent_attention.yaml
    sliding_window_attention.yaml
docs/
  blog/
    attention_layers.md
  specs/
    attention_layers.md
src/helion/
  core/
    errors/
      node_error.py
      config_schema_error.py
      duplicate_name_error.py
      unknown_type_error.py
    strict_model.py
    registry.py
    builder.py
  nn/
    layers/
      attention/
        attention_base.py
        rotary_embedding.py
        grouped_query_attention.py
        multi_head_latent_attention.py
        sliding_window_attention.py
tests/
  core/
  nn/layers/attention/
  _held_out/
```

## Attention Data Flow

```mermaid
flowchart LR
    Y["configs/layers/*.yaml"] --> B["load_layer_from_yaml"]
    B --> R["LAYERS Registry"]
    R --> L["Attention Layer (GQA / MLA / SWA / RoPE)"]
    X["tokens (B, T, D)"] --> L
    L --> O["dict: output, weights, query, key, value (, kv_latent)"]
```

## Quick Commands

```bash
# Run visible and held-out tests
.venv/bin/pytest -v

# Lint and type-check
.venv/bin/ruff check src tests
.venv/bin/mypy src
```

## Adding a Registered Component

1. Create one class per file under `src/helion/nn/layers/<family>/<class_snake_case>.py`.
2. Decorate it with `@LAYERS.register("<component_name>")`.
3. Export it in the package `__init__.py` and add a YAML config under `configs/layers/`.
4. Add mirrored tests under `tests/nn/layers/<family>/test_<class_snake_case>.py`.
