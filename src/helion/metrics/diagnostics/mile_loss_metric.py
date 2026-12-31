"""Diagnostic metric tracking MiLe Loss, vocabulary entropy, and entropy-based weights."""

from typing import Any

from torch import Tensor

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS


def _as_float(value: Any) -> float:
    """Convert scalar float or detached Tensor to Python float."""
    return float(value.detach().item()) if isinstance(value, Tensor) else float(value)


@METRICS.register("mile_loss")
class MiLeLossMetric(Metric):
    """Accumulates ``mile/loss``, ``mile/entropy_mean``, and ``mile/weight_mean`` when active."""

    def __init__(self) -> None:
        """Initialize running sums and sample count."""
        self._loss_sum = 0.0
        self._entropy_sum = 0.0
        self._weight_sum = 0.0
        self._count = 0

    def update(self, batch_outputs: dict[str, Any]) -> None:
        """Ingest ``mile_loss``, ``mile_entropy_mean``, and ``mile_weight_mean`` if present."""
        raw_loss = batch_outputs.get("mile_loss")
        if raw_loss is None:
            return
        self._loss_sum += _as_float(raw_loss)
        raw_ent = batch_outputs.get("mile_entropy_mean")
        if raw_ent is not None:
            self._entropy_sum += _as_float(raw_ent)
        raw_wt = batch_outputs.get("mile_weight_mean")
        if raw_wt is not None:
            self._weight_sum += _as_float(raw_wt)
        self._count += 1

    def compute(self) -> dict[str, float]:
        """Return ``mile/loss``, ``mile/entropy_mean``, ``mile/weight_mean``, or ``{}``."""
        if self._count == 0:
            return {}
        n = float(self._count)
        return {
            "mile/loss": self._loss_sum / n,
            "mile/entropy_mean": self._entropy_sum / n,
            "mile/weight_mean": self._weight_sum / n,
        }

    def reset(self) -> None:
        """Reset all accumulated MiLe diagnostic statistics."""
        self._loss_sum = 0.0
        self._entropy_sum = 0.0
        self._weight_sum = 0.0
        self._count = 0
