"""Diagnostic metric tracking online depth self-distillation KL and gate statistics."""

from typing import Any

from torch import Tensor

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS


def _as_float(value: Any) -> float:
    return float(value.detach().item()) if isinstance(value, Tensor) else float(value)


@METRICS.register("online_depth_distill")
class OnlineDepthDistillMetric(Metric):
    """Logs mean KL loss, gate accept fraction, and CE/PPL improvement % on distill steps."""

    def __init__(self) -> None:
        """Initialize rolling accumulators for online depth distillation telemetry."""
        self._kl_sum = 0.0
        self._accept_sum = 0.0
        self._loss_improv_sum = 0.0
        self._ppl_improv_sum = 0.0
        self._count = 0

    def update(self, batch_outputs: dict[str, Any]) -> None:
        """Ingest online distillation fields when emitted by ``StepRunner``."""
        if "online_distill_accept_frac" not in batch_outputs:
            return
        self._kl_sum += _as_float(batch_outputs.get("online_distill_kl", 0.0))
        self._accept_sum += _as_float(batch_outputs["online_distill_accept_frac"])
        self._loss_improv_sum += _as_float(batch_outputs.get("online_distill_loss_improv_pct", 0.0))
        self._ppl_improv_sum += _as_float(batch_outputs.get("online_distill_ppl_improv_pct", 0.0))
        self._count += 1

    def compute(self) -> dict[str, float]:
        """Return averaged online distillation metrics, or ``{}`` when no distill step ran."""
        if self._count == 0:
            return {}
        inv = 1.0 / float(self._count)
        return {
            "online_distill/kl_loss": self._kl_sum * inv,
            "online_distill/accept_frac": self._accept_sum * inv,
            "online_distill/loss_improv_pct": self._loss_improv_sum * inv,
            "online_distill/ppl_improv_pct": self._ppl_improv_sum * inv,
        }

    def reset(self) -> None:
        """Reset all accumulators."""
        self._kl_sum = 0.0
        self._accept_sum = 0.0
        self._loss_improv_sum = 0.0
        self._ppl_improv_sum = 0.0
        self._count = 0
