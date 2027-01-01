"""Looped-model ELR health and per-loop MTP loss diagnostic metric."""

import math
from collections.abc import Mapping
from typing import Any

from torch import Tensor

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS

_MAX_KEYS: tuple[str, ...] = (
    "loop/act_rms_max",
    "loop/state_delta_norm_max",
    "loop/dead_grad_count",
    "loop/is_blowing_up",
)
_MEAN_KEYS: tuple[str, ...] = (
    "loop/head_grad_norm",
    "loop/adapter_grad_norm",
)


def _as_float(value: float | int | Tensor) -> float:
    return float(value.detach().item()) if isinstance(value, Tensor) else float(value)


@METRICS.register("loop_health")
class LoopHealth(Metric):
    """Aggregates ``LoopHealthProbe`` diagnostics and per-loop MTP CE/perplexity."""

    def __init__(self, max_exponent: float = 80.0) -> None:
        """Initialize running accumulators for ELR health and per-loop MTP stats."""
        if max_exponent <= 0.0:
            raise ValueError(f"max_exponent must be > 0, got {max_exponent}.")
        self.max_exponent = max_exponent
        self._max_vals: dict[str, float] = {}
        self._mean_sums: dict[str, float] = {}
        self._mean_counts: dict[str, int] = {}
        self._mtp_sums: dict[int, float] = {}
        self._mtp_counts: dict[int, int] = {}

    def update(self, batch_outputs: dict[str, Any]) -> None:
        """Ingest ``loop/*`` probe scalars and optional ``per_loop_mtp_loss`` map."""
        for key in _MAX_KEYS:
            raw = batch_outputs.get(key)
            if raw is None:
                continue
            val = _as_float(raw)
            if math.isnan(val):
                continue
            prev = self._max_vals.get(key)
            self._max_vals[key] = val if prev is None else max(prev, val)
        for key in _MEAN_KEYS:
            raw = batch_outputs.get(key)
            if raw is None:
                continue
            val = _as_float(raw)
            if not math.isfinite(val):
                continue
            self._mean_sums[key] = self._mean_sums.get(key, 0.0) + val
            self._mean_counts[key] = self._mean_counts.get(key, 0) + 1
        per_loop_mtp = batch_outputs.get("per_loop_mtp_loss")
        if isinstance(per_loop_mtp, Mapping) and per_loop_mtp:
            for raw_k, raw_loss in per_loop_mtp.items():
                if isinstance(raw_k, bool):
                    continue
                k = int(raw_k)
                if k < 1:
                    continue
                loss_val = _as_float(raw_loss)
                if not math.isfinite(loss_val):
                    continue
                self._mtp_sums[k] = self._mtp_sums.get(k, 0.0) + loss_val
                self._mtp_counts[k] = self._mtp_counts.get(k, 0) + 1

    def compute(self) -> dict[str, float]:
        """Return observed ``loop/*`` and ``mtp/{loss,ppl}_by_loop/k{k}`` scalars, or ``{}``."""
        result: dict[str, float] = dict(self._max_vals)
        for key in _MEAN_KEYS:
            count = self._mean_counts.get(key, 0)
            if count > 0:
                result[key] = self._mean_sums[key] / float(count)
        for k in sorted(self._mtp_sums):
            count = self._mtp_counts[k]
            if count <= 0:
                continue
            avg_loss = self._mtp_sums[k] / float(count)
            clamped = min(max(avg_loss, -self.max_exponent), self.max_exponent)
            result[f"mtp/loss_by_loop/k{k}"] = avg_loss
            result[f"mtp/ppl_by_loop/k{k}"] = math.exp(clamped)
        return result

    def reset(self) -> None:
        """Clear accumulated loop health and per-loop MTP accumulators."""
        self._max_vals.clear()
        self._mean_sums.clear()
        self._mean_counts.clear()
        self._mtp_sums.clear()
        self._mtp_counts.clear()
