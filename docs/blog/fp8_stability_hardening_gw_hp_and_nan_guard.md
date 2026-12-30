# Production FP8 Stability Hardening: Non-Finite Step Skip, `rowwise_with_gw_hp` & Watchdog

## Why

Our live 7B **Elastic Latent Recurrence (ELR)** run on a single **NVIDIA RTX PRO 6000 Blackwell** trains steadily at **`4,160 tok/s`** and **`71.7 GiB` video random-access memory (VRAM)** using dynamic `rowwise` 8-bit floating-point (**FP8**) precision. However, on long multi-day pretraining runs, four silent stability risks still existed:

1. **Disabled `GradScaler` lets bad updates through:** Under 16-bit brain floating-point (**BF16**) autocast, PyTorch disables `GradScaler`. If a single rare batch ever produces a Not-a-Number (**NaN**) or infinity (**Inf**) loss or gradient, `optimizer.step()` silently writes NaN into all **`6.785B` weights**, ruining the run.
2. **Weight-gradient (`dW`) noise accumulates across tokens and loops:** Standard `rowwise` FP8 runs all three matrix multiplies (**GEMMs**: forward `X @ W.T`, input gradient `dY @ W`, and weight gradient `dW = dY.T @ X`) in FP8. For `dW`, every weight update sums across **`16,384` tokens** per microbatch — and across **`k = 1..8` loops** in the shared ELR core.
3. **Outlier-heavy boundary layers and sigmoid gates:** The very first layer (`prelude.g0.0`), the final layer (`coda.g2.1`), and the sigmoid `output_gate` layers see the sharpest activation spikes.
4. **No monitoring after step 20:** `[FP8 Debug]` disabled itself automatically after step 20, leaving late-run spikes or weight drift unflagged.

## What

On branch `feat/fp8-stability-hardening` (kept as an open, ready-to-merge safety PR — **not** merged into `main` until needed), we implemented **4 production FP8 stability hardenings** using only PyTorch/TorchTitan's **stable** APIs (no broken prototype microscaling FP8 path):

1. **Zero-cost non-finite (`NaN`/`Inf`) step-skip guard:** `StepRunner` fuses `clip_grad_norm_` and loss finiteness into **one** device-to-host (**D2H**) sync, skips `optimizer.step()` and Mixture-of-Experts (**MoE**) router bias updates on non-finite updates, clears `.grad` and pending `HistogramWatcher` state, handles `GradScaler` + non-finite loss safely, and tracks `skipped_step` / `skipped_steps_total`.
2. **`rowwise_with_gw_hp` FP8 recipe with pre-mutation fallback:** Uses the official stable `torchao.float8` recipe that keeps `dW` in BF16 while keeping forward and `dX` in fast dynamic `rowwise` FP8. Resolves the recipe config **before** mutating the model and falls back cleanly to `rowwise` if unavailable.
3. **Boundary & gate BF16 exclusions:** Adds `output_gate`, `prelude.g0.0`, and `coda.g2.1` to `skip_module_patterns` in both 7B RTX PRO 6000 configs (**`216` FP8 / `562` kept linears** on 7B Dense Looped; **`216` FP8 / `51` kept** on 7B Dense).
4. **Always-on zero-sync watchdog:** `Fp8Diagnostics.watch_step()` checks already-computed Python scalars after `debug_steps` with zero extra GPU syncs, and scans FP8 weight magnitudes (without scanning gradients) every `watchdog_weight_interval: 500` steps.

**One-line checkpoint-compatible toggle:** All checkpoints share the exact same 32-bit floating-point (**FP32**) `state_dict` keys and `Muon8Bit` states. You can switch between `fp8_recipe: rowwise_with_gw_hp` (**Option B**, max stability) and `fp8_recipe: rowwise` (**Option A**, max speed keeping all 3 other guards) with a single Yet Another Markup Language (**YAML**) line edit and auto-resume cleanly.

---

## How the Four Stability Layers Fit Together

```mermaid
flowchart LR
    A["FP8 Layers (216 interior GEMMs)"] --> B["rowwise_with_gw_hp (BF16 dW)"]
    C["Sensitive Layers (562 kept: entry, exit, output_gate, ELR)"] --> D["High precision (BF16 compute / FP32 masters)"]
    B --> E["Fused clip_grad_norm + loss_finite (1 D2H sync)"]
    D --> E
    E -->|"finite"| F["Muon8Bit / AdamW8Bit step()"]
    E -->|"NaN / Inf"| G["Skip step + zero_grad + increment counter"]
    F --> H["Zero-sync watch_step() + 500-step weight scan"]
    G --> H
```

*What to notice: Every layer works independently — even if you switch `fp8_recipe` back to `rowwise` for full speed, the non-finite step-skip guard, boundary/gate exclusions, and post-step-20 watchdog stay active.*

---

## Two Tiny Worked Examples

### 1. Why a single `NaN` step kills a `bf16` + FP8 run without a skip guard

In `bf16` training, `GradScaler` is turned off (`scaler.is_enabled() == False`). Suppose step `42,100` hits one corrupted document and produces `g_norm = inf`:

- **Without the guard:** `clip_grad_norm_` multiplies every gradient by `1.0 / inf = 0.0` (or `inf / inf = nan`). `optimizer.step()` executes anyway and turns **all `6.785B` weights into `NaN`**. Recovery requires reverting to the last checkpoint.
- **With our guard:** `StepRunner` checks `(not math.isfinite(g_norm)) or (not loss_is_finite)` in the **same single D2H sync** as `clip_grad_norm_`, skips `optimizer.step()`, clears `.grad`, logs `[FP8 Watchdog]`, and moves cleanly to step `42,101`.

### 2. Why `rowwise_with_gw_hp` helps looped ELR models specifically

In a single linear layer `Y = X @ W.T`, backward computes two matrix multiplies:

- `dX = dY @ W` (activation gradient) — each output element sums over `D = 3,072` channels.
- `dW = dY.T @ X` (weight gradient) — each output element sums over **`B × T = 2 × 8,192 = 16,384` tokens** (and in our shared ELR core, **up to `8 × 16,384 = 131,072` token contributions per step**!).

FP8 E4M3 only has 3 mantissa bits (~1 decimal digit of precision). Keeping `dW` in BF16 (7 mantissa bits) eliminates systematic rounding drift during long sums across `16K–131K` tokens without sacrificing FP8 speed on forward and `dX`.

---

## Verbatim Code Snippets

### Safe non-finite step-skip with `GradScaler` handling (`src/helion/training/engine/step_runner.py`)

```python
    def _handle_non_finite_step(
        self, step: int, g_norm: float, loss_is_finite: bool
    ) -> None:
        """Record, clear pending watchers, and skip optimizer step safely on non-finite updates."""
        self._skipped_non_finite_steps += 1
        logger.warning(
            "Step {}: non-finite update (grad_norm={}, loss_finite={}); "
            "skipping optimizer step (total_skipped={}).",
            step, g_norm, loss_is_finite, self._skipped_non_finite_steps,
        )
        if self.histogram_watcher is not None:
            self.histogram_watcher._before.clear()
            self.histogram_watcher.set_active(False)
        if not self.scaler.is_enabled():
            self.optimizer.zero_grad(set_to_none=True)
            return
        if not math.isfinite(g_norm):
            self.scaler.step(self.optimizer)
            self.scaler.update()
            return
        # Finite grads + non-finite loss: scaler.step() would still apply updates.
        self.optimizer.zero_grad(set_to_none=True)
        self.scaler.update(new_scale=self.scaler.get_scale() * self.scaler.get_backoff_factor())
```

### Pre-mutation `rowwise_with_gw_hp` config fallback (`src/helion/training/engine/torch_titan_fp8_preparer.py`)

```python
    @classmethod
    def _resolve_float8_config(cls, recipe: str) -> tuple[str, Any, str]:
        """Resolve ``Float8LinearConfig`` before mutating model; fallback ``gw_hp`` -> rowwise."""
        if recipe == "rowwise_with_gw_hp":
            try:
                return recipe, cls._build_fp8_config(recipe), recipe
            except (ValueError, KeyError, AttributeError) as exc:
                logger.warning(
                    "rowwise_with_gw_hp unavailable ({}); falling back to dynamic rowwise FP8.",
                    exc,
                )
                return "rowwise", cls._build_fp8_config("rowwise"), "rowwise fallback"
        return recipe, cls._build_fp8_config(recipe), recipe
```

### Zero-sync post-debug watchdog (`src/helion/training/engine/fp8_diagnostics.py`)

```python
    @torch.no_grad()
    def watch_step(
        self, step: int, loss: float, batch_out: Mapping[str, Any], grad_clip_norm: float,
    ) -> dict[str, float]:
        """Zero-sync post-debug watchdog reading already-computed loss, grad_norm, and skips."""
        if step <= self._end_step:
            return {}
        g_norm = float(batch_out.get("grad_norm", 0.0))
        skipped = float(batch_out.get("skipped_step", 0.0)) > 0.0
        skipped_total = float(batch_out.get("skipped_steps_total", 0.0))
        has_nf = (not math.isfinite(loss)) or (not math.isfinite(g_norm))
        scalars: dict[str, float] = {}
        if has_nf or skipped:
            logger.error(
                "[FP8 Watchdog] step {}: non-finite/skipped update "
                "(loss={} gnorm={} skipped={} total_skipped={})",
                step, loss, g_norm, skipped, int(skipped_total),
            )
            scalars["fp8_watchdog/skipped_steps_total"] = skipped_total
```

---

## Speed vs Stability Options & Honest Limits

| Option | `fp8_recipe` | Extra Safety Guards | Expected 7B `k=1` Speed (SM120) |
| --- | --- | --- | --- |
| Current `main` | `rowwise` (with `mxfp8` auto-fallback) | Debug steps 1–20 only | **`4,160 tok/s` (live measured)** |
| **Option A** (1-line YAML change on PR #128) | `rowwise` | Non-finite skip + watchdog + layer 0/55/`output_gate` BF16 | `~4,000–4,100 tok/s` (~`-1–4%`) |
| **Option B** (PR #128 default) | `rowwise_with_gw_hp` | All of Option A + BF16 `dW` GEMM | `~3,550–3,850 tok/s` (~`-8–15%`) |

- **Verification:** `1,271 passed, 0 failed`, `ruff` clean, `mypy` clean (0 new errors), contract-only blind testing (`85/85`), and cold read-only code review (0 blockers; both Major findings fixed with regression tests).
- **Honest limits:** Live SM120 `tok/s` with `rowwise_with_gw_hp` has not yet been measured on the RTX PRO 6000 (`torchao` is not installed in the local dev venv). The branch is intentionally kept as an **open PR** so `main` stays at full `4,160 tok/s` until needed.
