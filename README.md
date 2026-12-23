# Helion

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![PyTorch](https://img.shields.io/badge/pytorch-2.4%2B-ee4c2c)
![Ruff](https://img.shields.io/badge/lint-ruff-261230)
![Mypy](https://img.shields.io/badge/types-mypy-blue)
![License](https://img.shields.io/badge/license-permissive%20only-green)
![Config](https://img.shields.io/badge/config-Section%209%20recipes-purple)

Modular, registry-driven **LLM pretraining stack** (extensible to VLM) with strict commercial permissive-license gating, **Pre-RMSNorm + QK-Norm + RoPE + DeepSeekMoE**, **Muon / AdamW**, gradient checkpointing, config-driven TensorBoard metrics, and **Google Colab / GCP** launchers.

```mermaid
flowchart LR
    D["Data + License Gate"] --> T["BPE / SuperBPE (tail 256 specials)"]
    T --> P["uint16 Packer (train + val)"]
    P --> R["RecipeRunner (Section 9 Nodes)"]
    R --> M["HelionLM / DeepSeekMoE (bf16 + Muon)"]
    M --> L["loguru train.log + TB + Plots"]
    L --> C["Colab / GCP (sync before stop)"]
```

## Layout
```text
configs/   layers/ blocks/ models/ losses/ metrics/ data/ processing/ training/
           visualization/ logging/ pipelines/ recipes/ cloud/ tokenizer/
src/helion/  core/ nn/ losses/ metrics/ data/ training/ evaluation/
             visualization/ logging_utils/ cloud/ cli/
tests/     1-to-1 mirrored tests + _held_out/
docs/      specs/ guides/ blog/
```

## Quickstart
```bash
# Run a Section 9 recipe (or override via example_custom.yaml)
python -m helion.cli.run --config configs/recipes/pretrain.yaml

# Stage 1 CPU tokenizer study (16k–128k)
helion-tokenizer study --config configs/tokenizer/stage1_study.yaml

# Trigger on Google Colab (mounts Drive, saves & downloads outputs) or GCP
helion-colab launch --config configs/cloud/colab.yaml --dry-run
helion-cloud launch --config configs/cloud/gcp.yaml --dry-run

# Lint, type-check & test (pre-commit runs ruff + pytest automatically)
.venv/bin/ruff check src tests && .venv/bin/mypy src && .venv/bin/pytest -q
```

## Links
- **Guides:** [Creating Configs](docs/guides/creating_configs.md) · [Colab CLI](docs/guides/colab_cli.md)
- **Docs:** [Blog Index](docs/blog/index.md) · [Changelog](CHANGELOG.md) · [Notices](NOTICE.md) · [Rules](AGENTS.md)
