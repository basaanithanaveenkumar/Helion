"""Total and per-layer gradient L2 norm diagnostic metric."""

from typing import Any

from torch import Tensor

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS


def _as_float(value: float | int | Tensor) -> float:
    return float(value.detach().item()) if isinstance(value, Tensor) else float(value)


@METRICS.register("gradient_norm")
class GradientNorm(Metric):
    """Tracks total gradient norm and optional per-layer gradient norms."""

    def __init__(self) -> None:
        """Initialize gradient norm accumulators."""
        self._total_sum = 0.0
        self._total_count = 0
        self._layer_sums: dict[str, float] = {}
        self._layer_counts: dict[str, int] = {}

    def update(self, batch_outputs: dict[str, Any]) -> None:
        """Ingest ``grad_norm`` and optional ``layer_grad_norms`` mapping."""
        if "grad_norm" in batch_outputs and batch_outputs["grad_norm"] is not None:
            self._total_sum += _as_float(batch_outputs["grad_norm"])
            self._total_count += 1
        layer_norms = batch_outputs.get("layer_grad_norms")
        if isinstance(layer_norms, dict):
            for name, val in layer_norms.items():
                self._layer_sums[name] = self._layer_sums.get(name, 0.0) + _as_float(val)
                self._layer_counts[name] = self._layer_counts.get(name, 0) + 1

    def compute(self) -> dict[str, float]:
        """Return ``{"gradient_norm/total": ..., "gradient_norm/<layer>": ...}``."""
        result: dict[str, float] = {}
        if self._total_count > 0:
            result["gradient_norm/total"] = self._total_sum / self._total_count
        for name in sorted(self._layer_sums):
            count = self._layer_counts[name]
            if count > 0:
                result[f"gradient_norm/{name}"] = self._layer_sums[name] / count
        return result

    def reset(self) -> None:
        """Clear accumulated gradient norms."""
        self._total_sum = 0.0
        self._total_count = 0
        self._layer_sums.clear()
        self._layer_counts.clear()
