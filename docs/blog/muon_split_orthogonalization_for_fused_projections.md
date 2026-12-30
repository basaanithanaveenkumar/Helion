# Component-Wise Muon Orthogonalization for Fused QKV & SwiGLU Projections

## Why

Fusing attention `Q`, `K`, `V` into one `qkv_projection` matrix (`[5120, 3072]` on Helion 7B) and SwiGLU `gate` + `up` into one `gate_up` matrix (`[16384, 3072]`) speeds up forward and backward general matrix multiplies (**GEMMs**).

However, when the **Muon** optimizer runs **Newton-Schulz** orthogonalization on those concatenated matrices, two subtle changes happen:

1. **Cross-component mixing:** `Q`, `K`, and `V` (or `gate` and `up`) share singular vectors during orthogonalization instead of orthogonalizing independently.
2. **Inflated aspect-ratio scaling (`sqrt(max(1, out / in))`):** The fused matrix is taller than its individual parts, which scales the step size up:

| Fused Weight (Helion 7B, `D = 3072`) | Unfused `scale_i` | Joint Fused `scale` | Difference |
| --- | --- | --- | --- |
| `qkv_projection` (`Q: 3072`, `K: 1024`, `V: 1024`) | `1.00 / 1.00 / 1.00` | `sqrt(5120 / 3072) = 1.29` | **`+29%` step size** |
| `gate_up` (`gate: 8192`, `up: 8192`) | `sqrt(8192 / 3072) = 1.63` | `sqrt(16384 / 3072) = 2.31` | **`+41%` step size** |

## What

On branch `feat/muon-split-fused-orthogonalization` (kept as **open PR #129**, **not** merged into `main` so the live run keeps going undisturbed), we added **component-wise split Muon orthogonalization** for both full-precision `Muon` and `Muon8Bit`:

- **`FusedParamSplits`** (`src/helion/training/optimizers/fused_param_splits.py`): automatically discovers all `112` fused weights on Helion 7B (`56` `qkv_projection` + `56` `gate_up`), including 8-bit floating-point (**FP8**) `Float8Linear` / `MXLinear` wrappers.
- **`Muon8BitSplitKernels`** (`src/helion/training/optimizers/muon_8bit_split_kernels.py`): splits momentum updates along row boundaries, orthogonalizes each component independently with its exact unfused `scale_i` and `transposed` flag, packs scales into a 1D 32-bit floating-point (**FP32**) tensor for zero warmup recompiles, and compiles lazily on the graphics processing unit (**GPU**) keyed by `(splits, transposed_flags, block_size, nesterov, ns_steps)`.
- **100% checkpoint compatible:** Zero change to `param_groups` (still 3 groups) or `optimizer.state_dict()` keys/shapes.

---

## How Split Muon Works

```mermaid
flowchart LR
    G["Fused gate_up [16384, 3072]"] --> M["Update int8 momentum buffer"]
    M --> S["Split rows: gate [8192, 3072] | up [8192, 3072]"]
    S --> N1["Newton-Schulz(gate) * sqrt(8192/3072)"]
    S --> N2["Newton-Schulz(up) * sqrt(8192/3072)"]
    N1 --> C["Concatenate & apply update"]
    N2 --> C
```

*What to notice: Forward and backward still execute the fast fused GEMM. Only inside the optimizer step are the rows split for independent Newton-Schulz orthogonalization — matching unfused `Muon` and `Muon8Bit` mathematically.*

---

## Worked Example: Exact 256-Block Quantization Alignment

In `Muon8Bit`, the momentum buffer is quantized in flat 256-element `int8` blocks. On Helion 7B (`in_dim = 3,072`):

- `3,072 / 256 = 12` exact blocks per row.
- Every row split boundary (`3,072 * 3,072`, `4,096 * 3,072`, `8,192 * 3,072`) lands on an **exact 256-element block boundary**.
- That means no quantization block ever straddles `Q`/`K`, `K`/`V`, or `gate`/`up` — producing exact parity with unfused `Muon8Bit`.

---

## Verbatim Code Snippets

### Auto-discovery of fused row splits (`src/helion/training/optimizers/fused_param_splits.py`)

```python
    @classmethod
    def discover(cls, model: nn.Module) -> dict[int, tuple[int, ...]]:
        """Return ``{id(weight): row_splits}`` for all fused QKV and SwiGLU projections."""
        splits: dict[int, tuple[int, ...]] = {}
        for mod in model.modules():
            if not bool(getattr(mod, "use_fused_projections", False)):
                continue
            if hasattr(mod, "qkv_projection"):
                cls._record_qkv(mod, splits)
            if hasattr(mod, "gate_up"):
                cls._record_gate_up(mod, splits)
        return splits
```

### Independent per-slice Newton-Schulz (`src/helion/training/optimizers/muon_8bit_split_kernels.py`)

```python
        for idx, (chunk, tr) in enumerate(
            zip(flat.split(splits, dim=0), transposed_flags, strict=True)
        ):
            ortho = _newton_schulz_static(chunk, ns_steps, tr)  # (s_i, in_dim)
            scaled_orthos.append(scalars[3 + idx] * ortho)  # (s_i, in_dim)
        delta = (-lr) * torch.cat(scaled_orthos, dim=0).view_as(param)  # (out_dim, in_dim)
```

---

## Honest Limits

- **When `in_dim % block_size != 0`:** A flat 256-element `int8` quantization block can straddle two component rows and share one scale (does not affect Helion 7B since `3,072 % 256 == 0`).
- **Build ordering:** `MuonBuilder.build(model)` and `Muon8BitBuilder.build(model)` key splits by `id(param)` and must run *after* FP8 / FSDP2 wrapping (`Trainer.__init__` already does this).
- **Intentionally unmerged:** Switching `split_fused_projections=True` changes the optimizer trajectory relative to joint fused orthogonalization (`+29%`/`+41%` scale change), so PR #129 is left open for clean A/B comparison before merging.
