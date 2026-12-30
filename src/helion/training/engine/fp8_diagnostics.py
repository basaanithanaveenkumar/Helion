"""Startup audit and initial-phase stability diagnostics for TorchTitan dynamic FP8 training."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn
from loguru import logger

from helion.training.engine.torch_titan_fp8_config import TorchTitanFp8Config

_ELR_TAGS = (
    "loop_conditioner", "entry_modulation", "adaptive_delta",
    "elr_modulator", "attn_cond", "ffn_cond",
)
_FP8_SAFE_WEIGHT_WARN = 200.0  # Warn well below E4M3 max representable magnitude (448).


class Fp8Diagnostics:
    """Zero-hook FP8 conversion audit and bounded initial-step stability monitor."""

    def __init__(
        self, model: nn.Module, config: TorchTitanFp8Config,
        device: torch.device, start_step: int = 0,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> None:
        """Index converted ``Float8Linear`` and skipped ELR/high-precision modules."""
        self.model, self.config, self.device = model, config, device
        self.optimizer = optimizer
        self._start_step = start_step
        self._end_step = start_step + config.debug_steps
        self._anomalies: list[str] = []
        self._last_tok_per_s = self._max_w_seen = self._max_g_seen = self._peak_vram_gb = 0.0
        self._fp8_modules: list[tuple[str, nn.Module]] = []
        self._kept_modules: list[tuple[str, nn.Module]] = []
        self._elr_modules: list[tuple[str, nn.Module]] = []
        self._eligible_plain: list[tuple[str, nn.Module]] = []
        self._index_modules()

    @staticmethod
    def _matches_any(fqn: str, patterns: tuple[str, ...] | list[str]) -> bool:
        low = fqn.lower()
        return any(pat.lower() in low for pat in patterns)

    def _index_modules(self) -> None:
        skip = self.config.skip_module_patterns
        for fqn, mod in self.model.named_modules():
            if not fqn:
                continue
            if type(mod).__name__ in ("Float8Linear", "MXLinear"):
                self._fp8_modules.append((fqn, mod))
            elif isinstance(mod, nn.Linear):
                self._kept_modules.append((fqn, mod))
                if not self._matches_any(fqn, skip):
                    self._eligible_plain.append((fqn, mod))
            if isinstance(mod, nn.Linear) and self._matches_any(fqn, _ELR_TAGS):
                self._elr_modules.append((fqn, mod))

    def is_active(self, step: int) -> bool:
        """Return True while ``step`` is inside the initial FP8 diagnostic window."""
        return self.config.debug_steps > 0 and self._start_step < step <= self._end_step

    def log_startup_audit(self) -> dict[str, Any]:
        """Log FP8 conversion counts, dtype histogram, and skip-list invariants at startup."""
        dev_info = str(self.device)
        if self.device.type == "cuda" and torch.cuda.is_available():
            cc = torch.cuda.get_device_capability(self.device)
            dev_info = f"{torch.cuda.get_device_name(self.device)} (SM{cc[0]}{cc[1]})"
        dtypes: dict[str, int] = {}
        for _, p in self.model.named_parameters():
            key = str(p.dtype).replace("torch.", "")
            dtypes[key] = dtypes.get(key, 0) + 1
        bad = [
            fqn for fqn, _ in self._fp8_modules
            if self._matches_any(fqn, self.config.skip_module_patterns)
        ]
        effective_recipe = str(getattr(self.model, "_helion_fp8_recipe", self.config.fp8_recipe))
        audit: dict[str, Any] = {
            "device": dev_info, "fp8_recipe": effective_recipe,
            "regional_compile": self.config.regional_compile,
            "debug_steps": self.config.debug_steps,
            "fp8_linear_count": len(self._fp8_modules),
            "kept_linear_count": len(self._kept_modules),
            "weight_dtypes": dtypes,
            "sample_converted": [n for n, _ in self._fp8_modules[:4]],
            "sample_skipped": [n for n, _ in self._kept_modules[:4]],
            "bad_skipped_converted": bad,
        }
        logger.info(
            "[FP8 Audit] device={} recipe={} regional_compile={} debug_steps={} "
            "converted={} kept={} dtypes={} sample_fp8={} sample_kept={}",
            dev_info, effective_recipe, self.config.regional_compile,
            self.config.debug_steps, len(self._fp8_modules), len(self._kept_modules),
            dtypes, audit["sample_converted"], audit["sample_skipped"],
        )
        if self.config.enabled and not self._fp8_modules:
            logger.error(
                "[FP8 Audit] 0 Float8Linear (or MXLinear) modules found — "
                "FP8 conversion did not apply!"
            )
        if bad:
            logger.error("[FP8 Audit] Sensitive module(s) converted to FP8: {}", bad[:8])
        return audit

    @torch.no_grad()
    def _measure_group(
        self, modules: list[tuple[str, nn.Module]], *, check_grads: bool = True
    ) -> tuple[float, float, int, int, float, list[str]]:
        """Return ``(max_abs_w, max_abs_g, nf_w, nf_g, zero_grad_frac, dead_sample)``."""
        max_w = max_g = 0.0
        nf_w = nf_g = zero_g = with_w = 0
        dead: list[str] = []
        for fqn, mod in modules:
            w = getattr(mod, "weight", None)
            if not isinstance(w, torch.Tensor):
                continue
            with_w += 1
            wf = w.detach().float()
            if not bool(torch.isfinite(wf).all().item()):
                nf_w += 1
            else:
                max_w = max(max_w, float(wf.abs().max().item()) if wf.numel() else 0.0)
            if not check_grads:
                continue
            if w.grad is None:
                zero_g += 1
                if len(dead) < 4:
                    dead.append(fqn)
                continue
            gf = w.grad.detach().float()
            if not bool(torch.isfinite(gf).all().item()):
                nf_g += 1
                continue
            g_max = float(gf.abs().max().item()) if gf.numel() else 0.0
            max_g = max(max_g, g_max)
            if g_max == 0.0:
                zero_g += 1
                if len(dead) < 4:
                    dead.append(fqn)
        return max_w, max_g, nf_w, nf_g, (zero_g / with_w if with_w > 0 else 0.0), dead

    def _record_warnings(
        self, step: int, loss: float, grad_norm: float, grad_clip_norm: float,
        max_w: float, nf_w: int, nf_g: int, zero_frac: float,
        dead_names: Sequence[str] = (), *, skipped: bool = False,
    ) -> bool:
        """Emit warnings for stability anomalies; return True if non-finite detected."""
        has_nf = (
            (not math.isfinite(loss)) or (not math.isfinite(grad_norm)) or nf_w > 0 or nf_g > 0
        )
        if has_nf:
            self._flag(
                step,
                f"non-finite (loss={loss}, grad_norm={grad_norm}, nf_w={nf_w}, nf_g={nf_g})",
                error=True,
            )
        elif loss > 20.0:
            self._flag(step, f"high loss={loss:.3f} (> 20.0)")
        if max_w > _FP8_SAFE_WEIGHT_WARN:
            self._flag(step, f"fp8_max_abs_w={max_w:.2f} (> {_FP8_SAFE_WEIGHT_WARN})")
        if math.isfinite(grad_norm) and grad_norm > 10.0 * max(grad_clip_norm, 1.0):
            self._flag(step, f"grad_norm={grad_norm:.2f} (> 10x clip)")
        if not skipped and step > self._start_step + 1 and zero_frac > 0.0:
            sample = f" sample={list(dead_names[:4])}" if dead_names else ""
            self._flag(step, f"fp8_zero_grad_frac={zero_frac:.3f} (dead/unreached layers){sample}")
        return has_nf

    def _format_lr(self, batch_out: Mapping[str, Any]) -> str:
        """Format active optimizer LR(s) for diagnostic logging."""
        if self.optimizer is None:
            return f" lr={float(batch_out['lr']):.2e}" if "lr" in batch_out else ""
        groups = self.optimizer.param_groups
        muon_lrs = [float(g["lr"]) for g in groups if g.get("use_muon")]
        other_lrs = [float(g["lr"]) for g in groups if not g.get("use_muon")]
        if muon_lrs and other_lrs:
            return f" lr={muon_lrs[0]:.2e}/{other_lrs[0]:.2e}"
        uniq = list(dict.fromkeys(float(g["lr"]) for g in groups))
        return " lr=" + "/".join(f"{v:.2e}" for v in uniq[:2]) if uniq else ""

    @staticmethod
    def _compute_tok_per_s(batch_out: Mapping[str, Any]) -> float:
        """Read ``tokens_per_second`` or derive from ``num_tokens / step_time_seconds``."""
        tok_s = float(batch_out.get("tokens_per_second", 0.0))
        if tok_s > 0.0:
            return tok_s
        step_s = float(batch_out.get("step_time_seconds", 0.0))
        if "num_tokens" in batch_out and step_s > 0.0:
            return float(batch_out["num_tokens"]) / max(step_s, 1e-9)
        return 0.0

    def _flag(self, step: int, detail: str, error: bool = False) -> None:
        msg = f"step {step}: {detail}"
        self._anomalies.append(msg)
        (logger.error if error else logger.warning)("[FP8 Debug] {}", msg)

    def _vram_stats(self, scalars: dict[str, float]) -> str:
        if self.device.type != "cuda" or not torch.cuda.is_available():
            return ""
        alloc = torch.cuda.memory_allocated(self.device) / (1024**3)
        peak = torch.cuda.max_memory_allocated(self.device) / (1024**3)
        self._peak_vram_gb = max(self._peak_vram_gb, peak)
        scalars["fp8_debug/vram_peak_gb"] = peak
        return f" vram={alloc:.1f}/{peak:.1f}GiB"

    def _log_final_summary(self) -> None:
        status = (
            "PASSED"
            if not self._anomalies
            else f"COMPLETED WITH {len(self._anomalies)} WARNING(S)"
        )
        logger.info(
            "[FP8 Diagnostics] {} (steps {}..{}): peak_w={:.3f} peak_g={:.3f} "
            "peak_vram={:.1f}GiB steady_tok/s={:.0f}. Per-step checks disabled.",
            status, self._start_step + 1, self._end_step,
            self._max_w_seen, self._max_g_seen, self._peak_vram_gb, self._last_tok_per_s,
        )

    @torch.no_grad()
    def inspect_step(
        self, step: int, loss: float, batch_out: Mapping[str, Any], grad_clip_norm: float,
    ) -> dict[str, float]:
        """Inspect weights, grads, loss, and VRAM for one step inside the debug window."""
        if not self.is_active(step):
            return {}
        target = self._fp8_modules if self._fp8_modules else self._eligible_plain
        max_w, max_g, nf_w, nf_g, zero_frac, dead = self._measure_group(target)
        elr_w, elr_g, _, _, _, _ = self._measure_group(self._elr_modules)
        g_norm, w_norm = float(batch_out.get("grad_norm", 0.0)), float(batch_out.get("weight_norm", 0.0))  # noqa: E501
        ratio = g_norm / max(w_norm, 1e-12)
        tok_s, z_loss = self._compute_tok_per_s(batch_out), float(batch_out.get("z_loss", 0.0))
        self._max_w_seen, self._max_g_seen = max(self._max_w_seen, max_w), max(self._max_g_seen, max_g)  # noqa: E501
        self._last_tok_per_s = tok_s if tok_s > 0 else self._last_tok_per_s
        scalars: dict[str, float] = {
            "fp8_debug/fp8_max_abs_w": max_w, "fp8_debug/fp8_max_abs_g": max_g,
            "fp8_debug/fp8_zero_grad_frac": zero_frac,
            "fp8_debug/elr_max_abs_w": elr_w, "fp8_debug/elr_max_abs_g": elr_g,
        }
        if math.isfinite(ratio):
            scalars["fp8_debug/grad_to_weight_ratio"] = ratio
        vram_str, lr_str = self._vram_stats(scalars), self._format_lr(batch_out)
        wait_s = float(batch_out.get("data_wait_seconds") or 0.0)
        skipped = float(batch_out.get("skipped_step", 0.0)) > 0.0
        has_nf = self._record_warnings(
            step, loss, g_norm, grad_clip_norm, max_w, nf_w, nf_g, zero_frac, dead,
            skipped=skipped,
        )
        logger.info(
            "[FP8 Debug step={}/{}] loss={:.4f} z={:.2e}{} gnorm={:.3f} g/w={:.2e} "
            "fp8_w={:.3f} fp8_g={:.3f} zero_g={:.2f} elr_w={:.3f} elr_g={:.3f} "
            "tok/s={:.0f} wait={:.2f}s{}",
            step, self._end_step, loss, z_loss, lr_str, g_norm, ratio,
            max_w, max_g, zero_frac, elr_w, elr_g, tok_s, wait_s, vram_str,
        )
        if (has_nf or skipped) and self.config.fail_on_non_finite:
            raise RuntimeError(f"FP8 fail_on_non_finite triggered at step {step}.")
        if step == self._end_step:
            self._log_final_summary()
        return scalars

    def _watch_weights_if_due(self, step: int, scalars: dict[str, float]) -> bool:
        """Scan FP8 target weight magnitudes on ``watchdog_weight_interval`` steps."""
        interval = self.config.watchdog_weight_interval
        if interval <= 0 or step % interval != 0:
            return False
        target = self._fp8_modules if self._fp8_modules else self._eligible_plain
        max_w, _max_g, nf_w, _nf_g, _zf, _dead = self._measure_group(target, check_grads=False)
        scalars["fp8_watchdog/fp8_max_abs_w"] = max_w
        if nf_w > 0:
            logger.error("[FP8 Watchdog] step {}: non-finite FP8 weight count={}", step, nf_w)
            return True
        if max_w > _FP8_SAFE_WEIGHT_WARN:
            logger.warning(
                "[FP8 Watchdog] step {}: fp8_max_abs_w={:.2f} (> {})",
                step, max_w, _FP8_SAFE_WEIGHT_WARN,
            )
        return False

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
        else:
            if loss > 20.0:
                logger.warning("[FP8 Watchdog] step {}: high loss={:.3f} (> 20.0)", step, loss)
            if g_norm > 25.0 * max(grad_clip_norm, 1.0):
                logger.warning(
                    "[FP8 Watchdog] step {}: grad_norm={:.2f} (> 25x clip)", step, g_norm
                )
        nf_w = self._watch_weights_if_due(step, scalars)
        if "fp8_watchdog/fp8_max_abs_w" in scalars:
            scalars["fp8_watchdog/skipped_steps_total"] = skipped_total
        if (has_nf or nf_w or skipped) and self.config.fail_on_non_finite:
            raise RuntimeError(f"FP8 watchdog fail_on_non_finite triggered at step {step}.")
        return scalars
