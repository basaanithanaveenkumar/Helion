# How We Pushed Helion 7B FP8 from 2,965 to 4,160 tok/s on a Single RTX PRO 6000

## Why

Training a **6.79B-parameter** (`6,785,048,064` unique weights) looped language model at native `seq_len = 8192` on **one** NVIDIA RTX PRO 6000 Blackwell (**96 GB VRAM**, `SM120`) leaves almost no room to waste. Our early **FP8** (8-bit floating-point) pretraining run worked numerically and drove loss down cleanly, yet it topped out around **`~2,965 tok/s`** (`2,945–2,982 tok/s`) while holding **`85.9 GiB`** peak **VRAM** (Video Random Access Memory) — dangerously close to out-of-memory cliffs and far slower than the GPU's Tensor Cores could sustain.

Every bottleneck we hit turned out to be classic single-GPU systems engineering: host data stalls, unfused elementwise kernels, Dynamo recompilation inside checkpoint frames, **double** gradient checkpointing, **~8,000 Python hook callbacks per step**, eager optimizer math, and synchronous 34.8 GB disk writes.

## What

Without touching model math, reducing `seq_len`, or changing checkpoint keys, our four-layer optimization stack moved the live RTX PRO 6000 run from **`2,965` → `4,160 tok/s` (`+40.3%`, ~359M tokens/day)** while dropping peak VRAM from **`85.9 GiB` → `71.7 GiB` (`-14.2 GiB`)**, pinning data-loader wait at **`wait = 0.00s`**, and smoothly driving training loss from **`11.3210` (step 1) → `9.4113` (step 100)** with `zero_g = 0.00`.

![Helion 7B FP8 Single-GPU Speedup](assets/fp8_7b_rtx6000_speedup_diagram.jpg)
*Notice how each number connects directly to one of the four cards on the right: parallel Rust-batched data prefetch pinned `wait = 0.00s`, fused SwiGLU/QKV + `rowwise` FP8 condensed the 7B model down to `266` FP8 **GEMM**s (General Matrix Multiplies), single-level checkpointing + detaching `796` `PortValidator` hooks slashed peak VRAM by `14.2 GiB` and eliminated Python overhead, and compiled `Muon8Bit` CUDA kernels + single-sync microbatch merging kept the GPU busy end to end.*

![Helion 7B BF16 vs FP8 Showcase Video](assets/helion_7b_fp8_showcase.mp4)
*Silent 30s showcase (1920×1080 @ 60fps): 2.0s kinetic animated `HELION 7B` intro, then 26.0s (86.7%) pure impact — paired BF16 vs. FP8 horizontal bars per 65,536-token optimizer step with a live single-step race (`15.75 s` vs `22.10 s`), simplified Looped Transformer (`Prelude 14L → 28 Shared Layers × k → Coda 14L`, up to 252 effective layers), and the real 3,700-step Stage 1 FP8 convergence curve (`10.83 → 3.10`, min `2.85`).*

![Helion 7B BF16 vs FP8 Animated Bar Comparison](assets/fp8_7b_rtx6000_bars.gif)
*Looping standalone bar comparison (1280×720 @ 30fps): BF16 slate (`#64748B`) vs. FP8 rowwise crimson (`#DC2626`) per 65,536-token optimizer step (`+40.3%` throughput, `1.40×` faster step time, `+103M tok/day`, `−14.2 GiB` peak VRAM) with the animated single-step completion race.*

## Layer 1 — Keeping the GPU Fed (`wait = 0.00s`)

Before optimizing a single GPU kernel, we noticed utilization gaps between steps. The streaming data pipeline was tokenizing one document at a time on Python's main thread and hammering the rolling shard manifest.

We replaced serial streaming with a bounded background daemon queue (`PrefetchDocQueue`) feeding Rust-parallel batch encoding (`HelionTokenizer.encode_batch()`, `3.32×` faster at `5.50M` vs `1.66M tok/s` bit-exact) plus thread-safe `bisect` manifest caching and async host-to-device copies. Here is the core queue setup pulled verbatim from `backup/fp8_training_7b_rtx6000pro:src/helion/data/packing/prefetch_doc_queue.py`:

```python
class PrefetchDocQueue:
    """Prefetches string documents from an iterable on a daemon thread in batches."""

    def __init__(
        self,
        docs: Iterable[str],
        buffer_docs: int = 128,
        stop_event: Any | None = None,
    ) -> None:
        if buffer_docs < 1:
            raise ValueError(f"buffer_docs must be >= 1, got {buffer_docs}.")
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=buffer_docs)
        self._external_stop = stop_event
        self._stop = threading.Event()
        self._eof = False
        self._deferred: Any | None = None
        self._thread = threading.Thread(target=self._run, args=(docs,), daemon=True)
        self._thread.start()
```

Across 4 delayed streaming sources, `PrefetchDocQueue` gave a `3.76×` feed speedup and drove live GPU wait time on RTX PRO 6000 down to `wait = 0.00s` on steps 2–20.

## Layer 2 — Fused Projections, Triton SwiGLU, and Dynamic FP8

On a modern Blackwell GPU, launching many small matrix multiplies and separate activation reads is memory-bandwidth-bound.

1. **Fused `QKV` and `gate_up`:** merging separate **Q/K/V** (Query/Key/Value) attention projections and **SwiGLU** (Swish-Gated Linear Unit) `gate`/`up` projections reduced the 7B model from `434` to **`266` FP8 GEMMs**.
2. **Fused Triton `FusedSiLUMul`:** instead of writing intermediate `g = silu(gate)` and `u = up` tensors to VRAM and reading them back, a single Triton kernel reads `(g, u)` once in **FP32** (32-bit float) registers and stores `silu(g) * u` directly (`src/helion/nn/layers/feedforward/fused_silu_mul.py`):

```python
    # Keep Triton JIT signatures unannotated except tl.constexpr (JIT resolves annotations).
    @triton.jit
    def _silu_mul_fwd_kernel(  # type: ignore[no-untyped-def]
        gate_up_ptr,
        out_ptr,
        n_rows,
        hidden,
        stride_in_row,
        stride_out_row,
        BLOCK: tl.constexpr,
    ):
        """Compute ``silu(g) * u`` in float32 for one row slice of ``gate_up``."""
        row = tl.program_id(0)
        col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = (row < n_rows) & (col < hidden)
        in_base = row * stride_in_row
        g = tl.load(gate_up_ptr + in_base + col, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(gate_up_ptr + in_base + hidden + col, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        y = (g * sig) * u
        tl.store(out_ptr + row * stride_out_row + col, y, mask=mask)
```

> **War story from SM120:** Our first live run crashed inside Triton 3.9 with `NameError: Cannot access global variable Any from within @jit'ed function` because `@triton.jit` inspects type annotations at compile time. Stripping non-`tl.constexpr` annotations fixed compilation instantly.

3. **Selective Dynamic FP8 (`TorchTitanFp8Preparer`):** Sensitive boundaries — embeddings, `lm_head`, norms, routers, and **ELR** (Enhanced Looped Reasoning) conditioning gates — stay in high precision (**BF16** / 16-bit Brain Floating Point, and FP32), while the `266` large `nn.Linear` projections convert to dynamic `torchao` FP8. On Blackwell (`SM100+`/`SM120`), we attempt native `mxfp8_rceil` microscaling and safely fall back to `rowwise` dynamic FP8 if the installed `torchao` build lacks `MXLinearConfig` (`src/helion/training/engine/torch_titan_fp8_preparer.py`):

```python
        if config.fp8_recipe == "mxfp8":
            try:
                converted = cls._apply_mxfp8(model, _filter)
                logger.info(
                    "Applied TorchTitan MXFP8 (recipe=mxfp8_rceil) skipping {}",
                    config.skip_module_patterns,
                )
                return converted
            except (ImportError, AttributeError, ValueError, RuntimeError, TypeError) as exc:
                logger.warning(
                    "MXFP8 unavailable ({}); falling back to dynamic rowwise FP8.", exc
                )
                return cls._apply_float8_training(
                    model, "rowwise", _filter, "rowwise fallback", config.skip_module_patterns
                )
```

That fallback actually saved our run on `torchao 0.18.0`, where `MXLinearConfig` had been moved/removed from `torchao.prototype.mx_formats`. Training kept running smoothly on `rowwise` FP8 instead of crashing on boot (`converted=266, kept=512`).

## Layer 3 — Leaf Compilation, Single-Level Checkpointing & Hook Detachment

Three subtle graph-level overheads were burning massive compute and Python time on every single step:

### 3a. Compiling leaves instead of stages (`CompileTargets`)

Wrapping entire checkpointed `prelude`/`core`/`coda` stages with `torch.compile` triggered Dynamo recompilation storms (`recompile_limit=8` hit on `use_ckpt == True`) because checkpoint frames disable Dynamo. Compiling standalone compute leaves (`GroupedQueryAttention`, `SlidingWindowAttention`, `SwiGLU`, `RMSNorm`, `AdaptiveDeltaUpdate`, `EntryModulation`, `LoopConditionedSublayer`) keeps compiled graphs completely outside checkpoint boundaries — and compiles in-place with zero `_orig_mod.` checkpoint key pollution (`src/helion/training/engine/compile_targets.py`):

```python
    @staticmethod
    def compile_leaves(model: nn.Module) -> int:
        """Compile each leaf in-place; return how many were compiled (0 means none found)."""
        leaves = CompileTargets.find_leaves(model)
        if not leaves:
            return 0
        # Leaves of one class share a code object; window size / train-eval adds a few variants.
        cfg = torch._dynamo.config
        cfg.recompile_limit = max(int(cfg.recompile_limit), _MIN_RECOMPILE_LIMIT)
        for _, mod in leaves:
            if isinstance(mod, LoopConditionedSublayer):
                mod.compile_modulation()
            else:
                mod.compile()
```

### 3b. Removing nested double gradient checkpointing (`SegmentCheckpointer`)

Previously, `prelude`, `core.block`, and `coda` each wrapped their entire stage in an outer `checkpoint()` **while** layers inside also ran inner `checkpoint()` every 4 layers — recomputing forward passes twice in backward (~3× forward compute instead of ~2×). `SegmentCheckpointer` flattens a linear stage and runs **one** clean level of segment checkpointing (`checkpoint_every_n_layers: 4`), cutting wasted recompute while preserving exact gradients (`max_grad_diff = 0.00e+00`) (`src/helion/core/nodes/segment_checkpointer.py`):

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

        args: tuple[Tensor, ...] = (hidden, cond) if cond is not None else (hidden,)
        out = checkpoint(_exec_seg, *args, use_reentrant=False)
```

### 3c. Detaching `796` `PortValidator` hooks after step 1

Helion's Section 9 node contracts validate shapes and dtypes at runtime with PyTorch forward pre/post hooks. Leaving them permanently attached fired ~1,000 Python callbacks per forward pass (~8,000 per step with checkpointing × 4 microbatches). Step 1 still validates **every single contract**, and then `GraphModule.detach_port_hooks()` cleanly removes them (`src/helion/core/nodes/graph_module.py`):

```python
    def detach_port_hooks(self) -> int:
        """Remove all attached PortValidator forward pre/post hooks across nested graphs."""
        removed = 0
        for mod in self.modules():
            if isinstance(mod, GraphModule) and mod._port_hook_handles:
                for handle in mod._port_hook_handles:
                    handle.remove()
                removed += len(mod._port_hook_handles)
                mod._port_hook_handles.clear()
        return removed
```

Live log from step 1: `Detached 796 PortValidator hooks after step 1 contract check.`

## Layer 4 — Compiled `Muon8Bit`, Single-Sync Merge & Hardlinked Checkpoints

1. **Compiled `Muon8BitKernels`:** On 96 GB, `muon_8bit` keeps static memory (weights + optimizer states) around `57.7 GiB` instead of pushing ~84 GB with full FP32 AdamW states. Compiling the Newton-Schulz orthogonalization + blockwise `int8`/`uint8` dequantization kernels with `torch.compile(fn, dynamic=True)` (`src/helion/training/optimizers/muon_8bit_kernels.py`) eliminates Python launch gaps and safely falls back to eager if a kernel ever fails to compile:

```python
    @classmethod
    def _dispatch(
        cls, name: str, fn: Callable[..., Any], is_cuda: bool, use_compile: bool, *args: Any
    ) -> Any:
        """Run ``fn`` compiled on CUDA with per-kernel fallback across lazy compilation."""
        if not (is_cuda and use_compile and name not in cls._failed):
            return fn(*args)
        compiled = cls._compiled.get(name)
        if compiled is not None and name in cls._warmed:
            return compiled(*args)
        try:
            if compiled is None:
                compiled = torch.compile(fn, dynamic=True)
                cls._compiled[name] = compiled
            result = compiled(*args)
            cls._warmed.add(name)
            return result
        except Exception as exc:
            cls._compiled.pop(name, None)
            cls._failed.add(name)
            logger.warning(
                "Muon8BitKernels failed to compile '{}': {}; falling back to eager.", name, exc
            )
            return fn(*args)
```

2. **One **D2H** (Device-to-Host) sync per optimizer step:** `StepRunner._micro_step` packs 6 scalar diagnostics (`loss`, `z_loss`, `total_nll`, `valid_tokens`, `num_errors`, `num_bytes`) into a single device tensor and defers `.cpu().tolist()` until `_merge_micro_records` runs **after** `optimizer.step()`.
3. **Hardlinked 34.8 GB checkpoints:** writing `step_XXXXXXX.pt` **and** `latest.pt` (and multiple co-improving `best_*.pt` files) used to serialize the same 34.8 GB state repeatedly on the main thread. `CheckpointManager._atomic_hardlink_or_save` writes once and atomically hardlinks duplicates, with `OSError` fallback (`src/helion/training/checkpointing/checkpoint_manager.py`):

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

Raising `save_every_steps: 1000` and setting `histogram_every_steps: 0` removed the remaining periodic stalls.

## Measured Live Results (`NVIDIA RTX PRO 6000 Blackwell`, `SM120`)

| Metric | Before (early FP8 run) | After (4-layer stack) | Delta |
| --- | --- | --- | --- |
| Steady-state throughput | `~2,965 tok/s` (`2,945–2,982`) | **`4,160 tok/s`** (`4,075–4,167`) | **`+40.3%`** |
| Approx. tokens / day (24h, `seq_len=8192`) | `~256M tok/day` | **`~359M tok/day`** | `+103M tok/day` |
| Peak VRAM | `85.9 GiB` | **`71.7 GiB`** | **`-14.2 GiB`** |
| Static VRAM (weights + optimizer) | `57.7 GiB` | `57.7 GiB` | `0.0 GiB` |
| Data-loader wait (`wait=Xs`) | gaps between steps | **`0.00s`** (steps 2–20) | eliminated |
| `PortValidator` hooks per step (after step 1) | `796` active | **`0`** (detached) | `-796` hooks |
| FP8 GEMM count | `434` (unfused) | **`266`** (fused QKV + gate_up) | `-168` GEMMs |
| Live loss (`rowwise` FP8) | `11.29 -> 11.06` (steps 7–20) | **`11.32 -> 11.06 -> 10.83 -> 9.41`** (step 100) | clean descent (`zero_g=0.00`) |

## Honest Limits and Subtle Nuances

- **Not 1B tokens/day on 1× GPU:** at `6.79B` unique params with `seq_len = 8192` and activation checkpointing, `~4,160 tok/s` (`~359M tok/day`) hits real single-GPU FLOP/bandwidth ceilings. Reaching `1B+ tok/day` requires multi-GPU scaling or native hardware MXFP8 kernels once `torchao` stabilizes them on `SM120`.
- **Fused Muon orthogonalization nuance:** fusing `QKV` (`[5120, 3072]`) and `gate_up` (`[16384, 3072]`) orthogonalizes the concatenated matrix jointly rather than each sub-matrix separately. That is a subtle optimizer-trajectory choice (standard in fused Muon implementations), not a forward/backward math bug — and the smooth `11.32 -> 9.41` drop by step 100 confirms healthy convergence.
- **No free lunch on `debug_steps` vs steady state:** step 1 is always slower (`976 tok/s`) due to initial Triton/Dynamo kernel compilation and step-1 port checking, before settling to `4,075–4,167 tok/s` by step 2.
- **Earlier `WsdSchedule` fix mattered too:** the `rowwise` FP8 recipe only stabilized once two `WsdSchedule` bugs (LR clobbering and zero warmup) were fixed earlier; low-precision kernels were never the root cause of the step 1–8 divergence.
