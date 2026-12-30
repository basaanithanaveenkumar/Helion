"""Startup audit and initial-phase stability diagnostics for TorchTitan dynamic FP8 training."""

from __future__ import annotations

import math
from collections.abc import Mapping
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
    ) -> None:
        """Index converted ``Float8Linear`` and skipped ELR/high-precision modules."""
        self.model, self.config, self.device = model, config, device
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
            if type(mod).__name__ == "Float8Linear":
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
        audit: dict[str, Any] = {
            "device": dev_info, "fp8_recipe": self.config.fp8_recipe,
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
            dev_info, self.config.fp8_recipe, self.config.regional_compile,
            self.config.debug_steps, len(self._fp8_modules), len(self._kept_modules),
            dtypes, audit["sample_converted"], audit["sample_skipped"],
        )
        if self.config.enabled and not self._fp8_modules:
            logger.error("[FP8 Audit] 0 Float8Linear modules found — FP8 conversion did not apply!")
        if bad:
            logger.error("[FP8 Audit] Sensitive module(s) converted to FP8: {}", bad[:8])
        return audit

    @torch.no_grad()
    def _measure_group(
        self, modules: list[tuple[str, nn.Module]]
    ) -> tuple[float, float, int, int, float]:
        """Return ``(max_abs_w, max_abs_g, nonfinite_w, nonfinite_g, zero_grad_frac)``."""
        max_w = max_g = 0.0
        nf_w = nf_g = zero_g = with_w = 0
        for _, mod in modules:
            w = getattr(mod, "weight", None)
            if not isinstance(w, torch.Tensor):
                continue
            with_w += 1
            wf = w.detach().float()
            if not bool(torch.isfinite(wf).all().item()):
                nf_w += 1
            else:
                max_w = max(max_w, float(wf.abs().max().item()) if wf.numel() else 0.0)
            if w.grad is None:
                zero_g += 1
                continue
            gf = w.grad.detach().float()
            if not bool(torch.isfinite(gf).all().item()):
                nf_g += 1
                continue
            g_max = float(gf.abs().max().item()) if gf.numel() else 0.0
            max_g = max(max_g, g_max)
            zero_g += int(g_max == 0.0)
        return max_w, max_g, nf_w, nf_g, (zero_g / with_w if with_w > 0 else 0.0)

    def _record_warnings(
        self, step: int, loss: float, grad_norm: float, grad_clip_norm: float,
        max_w: float, nf_w: int, nf_g: int, zero_frac: float,
    ) -> bool:
        """Emit warnings for stability anomalies; return True if non-finite detected."""
        has_nf = (not math.isfinite(loss)) or nf_w > 0 or nf_g > 0
        if has_nf:
            self._flag(step, f"non-finite (loss={loss}, nf_w={nf_w}, nf_g={nf_g})", error=True)
        elif loss > 20.0:
            self._flag(step, f"high loss={loss:.3f} (> 20.0)")
        if max_w > _FP8_SAFE_WEIGHT_WARN:
            self._flag(step, f"fp8_max_abs_w={max_w:.2f} (> {_FP8_SAFE_WEIGHT_WARN})")
        if math.isfinite(grad_norm) and grad_norm > 10.0 * max(grad_clip_norm, 1.0):
            self._flag(step, f"grad_norm={grad_norm:.2f} (> 10x clip)")
        if step > self._start_step + 1 and zero_frac > 0.0:
            self._flag(step, f"fp8_zero_grad_frac={zero_frac:.3f} (dead/unreached layers)")
        return has_nf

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
        max_w, max_g, nf_w, nf_g, zero_frac = self._measure_group(target)
        elr_w, elr_g, _, _, _ = self._measure_group(self._elr_modules)
        g_norm, w_norm = float(batch_out.get("grad_norm", 0.0)), float(batch_out.get("weight_norm", 0.0))  # noqa: E501
        ratio = g_norm / max(w_norm, 1e-12)
        tok_s, z_loss = float(batch_out.get("tokens_per_second", 0.0)), float(batch_out.get("z_loss", 0.0))  # noqa: E501
        self._max_w_seen, self._max_g_seen = max(self._max_w_seen, max_w), max(self._max_g_seen, max_g)  # noqa: E501
        self._last_tok_per_s = tok_s if tok_s > 0 else self._last_tok_per_s
        scalars: dict[str, float] = {
            "fp8_debug/fp8_max_abs_w": max_w, "fp8_debug/fp8_max_abs_g": max_g,
            "fp8_debug/fp8_zero_grad_frac": zero_frac,
            "fp8_debug/elr_max_abs_w": elr_w, "fp8_debug/elr_max_abs_g": elr_g,
        }
        if math.isfinite(ratio):
            scalars["fp8_debug/grad_to_weight_ratio"] = ratio
        vram_str = self._vram_stats(scalars)
        has_nf = self._record_warnings(
            step, loss, g_norm, grad_clip_norm, max_w, nf_w, nf_g, zero_frac
        )
        logger.info(
            "[FP8 Debug step={}/{}] loss={:.4f} z={:.2e} gnorm={:.3f} g/w={:.2e} "
            "fp8_w={:.3f} fp8_g={:.3f} zero_g={:.2f} elr_w={:.3f} elr_g={:.3f} tok/s={:.0f}{}",
            step, self._end_step, loss, z_loss, g_norm, ratio,
            max_w, max_g, zero_frac, elr_w, elr_g, tok_s, vram_str,
        )
        if has_nf and self.config.fail_on_non_finite:
            raise RuntimeError(f"FP8 fail_on_non_finite triggered at step {step}.")
        if step == self._end_step:
            self._log_final_summary()
        return scalars
