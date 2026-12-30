# Pushing 7B FP8 Single-GPU Throughput: Fused Muon8Bit, Single-Level Checkpointing & MXFP8

## Why

After fixing the live learning-rate divergence in [PR #122](https://github.com/basaanithanaveenkumar/Helion/pull/122), **Helion 7B Dense Looped** (`6.785B` parameters, 56 layers, sequence length `8,192`, `batch_size=2`, `grad_accum_steps=4`) trained stably in 8-bit floating-point (**FP8**) precision on a single **NVIDIA RTX PRO 6000 Blackwell** (96 GB video random-access memory, **VRAM**, compute capability **SM120**).

Stability was solved — **speed was not.** The healthy baseline ran at **`2,965 tok/s` (~`256M tok/day`)**, far below what an SM120 Blackwell graphics processing unit (**GPU**) should deliver. Profiling the step loop uncovered **8 pure-software bottlenecks**:

1. Eager `Muon8Bit.step()` launched dozens of uncompiled quantization and Newton-Schulz kernels per matrix.
2. `LoopConditionedSublayer`, standalone `RMSNorm`, `AdaptiveDeltaUpdate`, and `EntryModulation` ran uncompiled outside `CompileTargets`.
3. `StepRunner._micro_step()` executed `.cpu()`, `.tolist()`, and `.item()` synchronization calls on every microbatch, stalling the GPU pipeline.
4. **Triple-nested gradient checkpointing** wrapped `prelude`, `core.block`, and `coda`, then wrapped inner layers, then wrapped leaf ops — recomputing forward passes roughly **~3× instead of ~1×**.
5. `PortValidator` kept ~1,000 Python forward pre/post shape-check hooks permanently attached (**~8,000 Python callbacks/step**).
6. `CheckpointManager.save_step()` called `torch.save()` **twice** (`step_XXXXXXX.pt` and `latest.pt` = **`69.6 GB`** synchronous write on 7B), and `histogram_every_steps: 500` hooked every layer periodically.
7. Remaining 32-bit floating-point (**FP32**) matrix multiplies ran without TensorFloat-32 (**TF32**) enabled.
8. Our RTX PRO 6000 config defaulted to `rowwise` FP8 instead of Blackwell's native microscaling FP8 (**MXFP8**) Tensor Core recipe, and used a `20k`-step `k=1` warmup instead of `10k`.

## What

We shipped all 8 fixes across two squash-merged PRs:

- **[PR #125](https://github.com/basaanithanaveenkumar/Helion/pull/125):** `Muon8BitKernels` (compiled pure-tensor optimizer steps with 1D tensor scalars), expanded leaf `torch.compile` (`311` standalone leaves on 7B Dense Looped), and deferred microbatch host syncs.
- **[PR #126](https://github.com/basaanithanaveenkumar/Helion/pull/126):** Single-level `SegmentCheckpointer`, post-step-1 `PortValidator` hook detachment, Blackwell native `mxfp8` with safe automatic fallback to `rowwise`, single-write hardlinked checkpoints (`34.8 GB` vs `69.6 GB`), `save_every_steps: 1000`, `histogram_every_steps: 0`, CUDA TF32 math, and `10,000`-step `k=1` warmup (~`655M` tokens).

**Verified headlines before live GPU restart:**

- **Checkpoint nesting depth:** `max_depth == 1` across real 7B Dense, 7B Dense Looped (`k=1, 3`), and 7B Mixture-of-Experts (**MoE**) (`route_replay=False` and `True`), with **`max_grad_diff = 0.00e+00`** vs uncheckpointed.
- **`torch.compile` stability:** **`0` recompiles** across warmup learning rates for `Muon8BitKernels`; **`2` graphs / `0` recompiles** across loops `k = 1..8` for `LoopConditionedSublayer`, `EntryModulation`, and `AdaptiveDeltaUpdate`; **zero graph breaks** across `detach_port_hooks()`.
- **Test suite:** **`1,256` passed, `0` failed** (`ruff` clean, `mypy` 0 issues across all touched/new source files), including contract-only blind testing and a cold read-only code review (**0 blockers**; both Major findings fixed with regression tests).

---

## Architecture: Triple-Nested vs Single-Level Checkpointing

Gradient checkpointing saves VRAM by throwing away intermediate activations during forward and recomputing them during backward. Doing it **once** costs ~1 extra forward pass. Nesting it **2 or 3 levels deep** forces the backward pass to recompute the same layers **multiple times**.

```mermaid
flowchart TD
    subgraph Old["Before PR #126: Nested Checkpointing (~3x Recompute)"]
        O1["Level 1: Outer stage checkpoint (prelude / core.block / coda)"] --> O2["Level 2: Every W/G layer and every 4th L layer"]
        O2 --> O3["Level 3: Leaf norm / attn / add / ffn ops"]
    end
    subgraph New["After PR #126: SegmentCheckpointer (max_depth = 1)"]
        N1["Segment 1: layers 0..3 (1 checkpoint)"] --> N2["Segment 2: layers 4..7 (1 checkpoint)"]
        N2 --> N3["... (7 segments total on 28L core)"]
    end
```

*What to notice: Segment checkpointing keeps strictly one checkpoint boundary every `checkpoint_every_n_layers = 4` layers. On 7B (`prelude` 14L + `core` 28L + `coda` 14L), that gives `4 + 7 + 4 = 15` flat segments at `k=1` — zero nesting and zero redundant recompute.*

And the full training step pipeline after PR #125 and PR #126 looks like this:

```mermaid
flowchart LR
    A["Step 1: PortValidator hooks active"] --> B["After step 1: detach_port_hooks()"]
    B --> C["Compiled leaves (311): GQA, SWA, SwiGLU, RMSNorm, ELR"]
    C --> D["Single-level SegmentCheckpointer (max_depth = 1)"]
    D --> E["Deferred scalar pack (zero microbatch syncs)"]
    E --> F["Compiled Muon8BitKernels (1D tensor scalars)"]
    F --> G["Every 1000 steps: 1 torch.save + atomic os.link latest.pt"]
```

*What to notice: Shape/dtype checks still guard step 1, then get out of the way. Compiled leaves stay outside `checkpoint()` frames so varying loop count `k` never forces recompiles.*

---

## Four Tiny Worked Examples

### 1. Why Python floats trigger `torch.compile` recompiles on every warmup step

Suppose your learning rate changes each step during warmup: `0.00010 → 0.00011 → 0.00012`.

- If you pass `lr` as a raw Python `float`, `torch.compile` specializes on that value or recompiles as arguments change shape/guard state.
- Packing `[momentum, lr, wd, scale]` into a **1D FP32 tensor** (`Muon8BitKernels.muon_scalars`) keeps the compiled kernel signature completely static. The kernel compiles **once** and runs every warmup step with **0 recompiles**.

### 2. Why single-level `SegmentCheckpointer` does NOT increase VRAM

A single hidden-state boundary tensor for Helion 7B (`batch_size=2`, `seq_len=8,192`, `model_dim=3,072`) in 16-bit brain floating-point (**BF16**, 2 bytes/element) takes:

```text
2 × 8,192 × 3,072 × 2 bytes = 96 MiB per segment boundary
```

- At **`k = 1`** (`15` segments): `15 × 96 MiB =` **`~1.4 GiB`** total boundary activations.
- At **`k = 8`** (`4 + 8×7 + 4 = 64` segments): `64 × 96 MiB =` **`~6.1 GiB`** total boundary activations.

Inside backward, only **one** 4-layer segment is recomputed at a time — so peak VRAM stays the same or drops slightly (~2–8 GiB headroom vs nested autograd frames) while eliminating redundant recompute.

### 3. Why `os.link` halves checkpoint stall time safely

Saving a 7B model + optimizer state (`step_XXXXXXX.pt`) writes **`34.8 GB`** to disk.

- **Before:** `CheckpointManager.save_step()` called `torch.save()` for `step_0001000.pt` (`34.8 GB`), then called `torch.save()` **again** for `latest.pt` (`34.8 GB`) = **`69.6 GB` synchronous write** freezing the GPU at 0%.
- **After:** Write `step_0001000.pt` once, create a Portable Operating System Interface (**POSIX**) hardlink `latest.pt.tmp → step_0001000.pt`, and atomically `replace()` `latest.pt`. Both filenames point to the same disk blocks (`st_ino`), writing **`34.8 GB`** total. Deleting `step_0001000.pt` later **still leaves `latest.pt` intact and readable** (reference count drops from `2` to `1`). If the filesystem raises `OSError` (for example, cross-device links), it falls back cleanly to `_atomic_save()`.

### 4. Honest hardware math: will a single RTX PRO 6000 hit 1B tokens/day at 7B?

**No.** Here is the physics for `6.785B` dense parameters with activation checkpointing (`~8N` floating-point operations, **FLOPs**, per token plus attention ≈ `~60 GFLOPs/token` at `k=1`):

- `1B tok/day` requires **`11,574 tok/s`** sustained → **`~695 TFLOP/s`** sustained.
- One RTX PRO 6000 dense FP8 peak is ~`1,000 TFLOP/s` (training does not use 2:4 sparsity). At realistic single-GPU Model FLOPs Utilization (**MFU**) of **35–55%** (`350–550 TFLOP/s`):
  - **At `k = 1` (steps 1–10,000):** expect **~5,500–8,500 tok/s** → **~475M–735M tok/day** (up ~2–2.8× from `256M tok/day`).
  - **After step 10,000 (`k ∈ {1, 2, 4, 6, 8}`, mean `k̄ = 4.0`):** effective depth is `140L` vs `56L` (`2.5×`), so expect **~2,200–3,400 tok/s** → **~190M–295M tok/day**.

Crossing `1B tok/day` at 7B dense requires `2×` RTX PRO 6000 (or `1×` B200 / `2×` H100), or a smaller active-parameter model.

---

## Verbatim Code Snippets

### Static 1D tensor scalars for compiled `Muon8Bit` (`src/helion/training/optimizers/muon_8bit_kernels.py`)

```python
    @staticmethod
    def muon_scalars(group: dict[str, Any], scale: float, device: torch.device) -> Tensor:
        """Pack Muon hyperparameters into a 1D fp32 device tensor to avoid recompiles."""
        lr = float(group["lr"])
        wd = 1.0 - lr * float(group["weight_decay"])
        return torch.tensor([float(group["momentum"]), lr, wd, scale], dtype=torch.float32, device=device)
```

### Single-level segment execution (`src/helion/core/nodes/segment_checkpointer.py`)

```python
        def _exec_seg(h: Tensor, *cond_args: Tensor) -> Tensor | tuple[Tensor, ...]:
            seg_cond = cond_args[0] if cond_args else None
            captured: list[Tensor] = []
            cur = h  # (B, T, D)
            for _name, sub, in_port, primary, extras, _is_coll, keep_prim in seg:
                raw = graph._call_mod(sub, {in_port: cur}, use_ckpt=False, cond=seg_cond)
                raw_map = raw if isinstance(raw, Mapping) else {primary: raw}
                cur = raw_map[primary]  # (B, T, D)
                captured.extend(raw_map[port] for port in extras)
                if keep_prim:
                    captured.append(cur)
            return (cur, *captured) if captured else cur
```

*What to notice: `use_ckpt=False` guarantees zero inner checkpointing inside every segment, while still capturing stacked `aux_loss` tensors for MoE models even when a `ModuleList` crosses a segment boundary.*

### Safe pre-mutation Blackwell MXFP8 conversion (`src/helion/training/engine/torch_titan_fp8_preparer.py`)

```python
    @classmethod
    def _apply_mxfp8(
        cls,
        model: nn.Module,
        filter_fn: Callable[[nn.Module, str], bool],
    ) -> nn.Module:
        """Validate all CUDA devices and ``torchao`` MXFP8 before mutating ``model``."""
        cuda_devs = {p.device for p in model.parameters() if p.is_cuda}
        for dev in cuda_devs:
            cc = torch.cuda.get_device_capability(dev)
            if cc < (10, 0):
                raise RuntimeError(
                    f"mxfp8 requires Blackwell (SM100+) GPU, got SM{cc[0]}{cc[1]} on {dev}."
                )
        from torchao.prototype.mx_formats import MXLinearConfig
        from torchao.quantization import quantize_

        mx_cfg = MXLinearConfig.from_recipe_name("mxfp8_rceil")
        quantize_(model, mx_cfg, filter_fn=filter_fn)
        setattr(model, "_helion_fp8_recipe", "mxfp8")
        return model
```

*What to notice: All device checks, imports, and config construction finish before `quantize_()` touches a single layer. If MXFP8 is unavailable, `_apply_fp8()` falls back to `rowwise`, skips already-converted `MXLinear`/`Float8Linear` modules, and reports the effective recipe in `Fp8Diagnostics`.*

### Atomic hardlinked checkpointing (`src/helion/training/checkpointing/checkpoint_manager.py`)

```python
    def _atomic_hardlink_or_save(
        self, src: Path, target: Path, payload: dict[str, Any]
    ) -> None:
        """Atomically hardlink ``target`` to ``src``; fall back to full save on ``OSError``."""
        tmp = target.with_suffix(target.suffix + ".tmp")
        try:
            tmp.unlink(missing_ok=True)
            os.link(src, tmp)
            tmp.replace(target)
        except OSError:
            tmp.unlink(missing_ok=True)
            self._atomic_save(payload, target)
```

---

## Honest Limits & Open Items

- **Not yet measured live on SM120:** Because `torchao` is not installed on our local RTX 3060 (`SM86`) dev box, live `MXLinear` conversion, MXFP8 + `torch.compile` interaction, and exact post-PR #125/#126 `tok/s` and peak VRAM still need to be read from the RTX PRO 6000 startup `[FP8 Audit]` and `[FP8 Debug]` logs after restarting `./scripts/fp8_7B_looped.sh`.
- **Full-precision `Muon` untouched:** `Muon8BitKernels` is wired only into `Muon8Bit` (`type: muon_8bit`). Normal full-precision `Muon` (`src/helion/training/optimizers/muon.py`) still runs eager Newton-Schulz and AdamW steps (it has no int8 blockwise quant/dequant overhead, and `muon_8bit` is needed anyway to fit 7B in 96 GB).
- **Hook detachment timing on fresh warmup runs:** Detaching `PortValidator` hooks after step 1 runs at `k=1` during the 10k-step warmup, so later `k > 1` loop counts and MoE `route_replay` paths are covered by unit/integration tests rather than live runtime hooks.
- **Unchanged compatibility:** Checkpoint `state_dict` keys, `seq_len = 8,192`, `muon_8bit` optimizer states, and cache paths remain 100% compatible — restarting `./scripts/fp8_7B_looped.sh` auto-resumes from your existing healthy checkpoint.
