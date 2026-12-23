"""Maximum attention logit magnitude per layer and globally."""

from typing import Any

from torch import Tensor

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS


def _as_float(value: float | int | Tensor) -> float:
    return float(value.detach().item()) if isinstance(value, Tensor) else float(value)


@METRICS.register("attention_logit_max")
class AttentionLogitMax(Metric):
    """Tracks max absolute pre-mask attention logit globally and per layer."""

    def __init__(self) -> None:
        """Initialize per-layer maximum tracker."""
        self._layer_max: dict[int, float] = {}

    def update(self, batch_outputs: dict[str, Any]) -> None:
        """Ingest ``attention_logit_max`` (list of per-layer scalars or single float)."""
        raw = batch_outputs.get("attention_logit_max")
        if raw is None:
            return
        values = raw if isinstance(raw, (list, tuple)) else [raw]
        for idx, item in enumerate(values):
            val = _as_float(item)
            prev = self._layer_max.get(idx)
            self._layer_max[idx] = val if prev is None else max(prev, val)

    def compute(self) -> dict[str, float]:
        """Return ``{"attention_logit_max/global": ..., "attention_logit_max/layer_<i>": ...}``."""
        if not self._layer_max:
            return {}
        result: dict[str, float] = {
            "attention_logit_max/global": max(self._layer_max.values()),
        }
        for idx in sorted(self._layer_max):
            result[f"attention_logit_max/layer_{idx}"] = self._layer_max[idx]
        return result

    def reset(self) -> None:
        """Clear accumulated attention logit maxima."""
        self._layer_max.clear()
