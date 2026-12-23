# Section 9 Config-Driven Nodes, Muon Optimizer, Gradient Checkpointing, and Colab CLI

## Why
As a Machine Learning (ML) codebase grows, flat hyperparameter Yet-Another-Markup-Language (YAML) files drift out of sync with tensor shapes, layer swaps break checkpoints silently, AdamW memory dominates large 2D weight matrices, and running quick Graphics Processing Unit (GPU) checks on Google Colab turns into brittle notebook copy-pasting.

## What
This update brings Helion into full **Section 9** compliance and adds three core capabilities:
- **Section 9 Node Contracts (`PortSpec` + `PortValidator` + `GraphValidator` + `GraphModule` + `RecipeRunner`):** All **11** `NodeError` exception classes, load/build/runtime checks via non-invasive forward hooks (reading only `.shape`/`.dtype`, zero device sync, unchanged `state_dict` keys), and `configs/recipes/pretrain.yaml` + annotated `configs/recipes/example_custom.yaml`.
- **Reorganized `src/helion/training/` + Registered `Muon` Optimizer (`OPTIMIZERS` `"muon"`):** Split into `optimizers/`, `schedules/`, `checkpointing/`, and `engine/`; `Muon` applies 5-step quintic Newton-Schulz orthogonalized Nesterov momentum to hidden 2D+ matrices and AdamW to embeddings, heads, norms, and biases (with `WarmupCosine` scaling each group proportionally from its own `initial_lr`).
- **Gradient Checkpointing + `google-colab-cli` Command-Line Interface (CLI) Launcher (`LAUNCHERS` `"colab"`):** Configurable `use_gradient_checkpointing` in `HelionLM`, `GraphModule`, and `TrainConfig`; `helion-colab` wraps `googlecolab/google-colab-cli` with Google Drive mounting on by default, Drive saving, local download on completion/interrupt, and pre-commit hooks running `ruff` + `pytest`.

## Ideas from Scratch

### 1. Why Muon Orthogonalizes Gradient Updates
In standard **AdamW**, each weight entry gets divided by its own running root-mean-square gradient. For a 2D weight matrix, that still lets a few dominant directions drown out the rest. **Muon** instead runs 5 fast matrix-multiply steps (**quintic Newton-Schulz iteration** with coefficients `(3.4445, -4.7750, 2.0315)`) to push the momentum update close to an orthogonal matrix, boosting learning along underrepresented directions while cutting optimizer state memory in half relative to AdamW (one momentum buffer instead of two).

```mermaid
flowchart LR
    G["Hidden 2D Weight Grad"] --> M["Nesterov Momentum"]
    M --> NS["5x Quintic Newton-Schulz"]
    NS --> S["Scale by sqrt(max(1, rows/cols))"]
    S --> U["Update Hidden Weight"]
    E["Embed / Head / 1D Norm"] --> A["AdamW Group (in same Optimizer)"]
```
*Notice:* One `Muon` optimizer instance cleanly updates both parameter families inside the standard `Trainer` loop while preserving each group's separate learning rate (`0.02` vs `0.0003`).

### 2. Zero-Sync Section 9 Runtime Contracts
Attaching wrapper `nn.Module` classes around layers would rename every `state_dict` key and break checkpoints. Helion instead attaches PyTorch **forward pre/post hooks** reading only `.shape` and `.dtype`—never tensor values—so runtime contract checks add zero GPU–Central Processing Unit (CPU) sync and leave outputs, gradients, Random Number Generator (RNG) state, and `state_dict` keys untouched.

## Limitations & Open Work
- No live benchmark run comparing `Muon` vs `AdamW` validation loss or gradient-checkpointing VRAM/throughput has been executed yet (unit tests verify convergence, LR scaling, and exact gradient equivalence on CPU).
- `ColabLauncher` is verified via `--dry-run` and mocked subprocess tests; no live Colab runtime was allocated in Continuous Integration (CI).
- `deepseek_v4_pro_moe.yaml` (**Mixture of Experts (MoE)**: 384 routed, 6 active, 1 shared) is a full-scale Section 9 architecture graph validated structurally on CPU; multi-GPU distributed execution is future work.
