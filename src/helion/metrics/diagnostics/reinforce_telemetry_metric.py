"""Diagnostic metric tracking REINFORCE++ and RLOO post-training telemetry."""

from typing import Any

from torch import Tensor

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS


def _as_float(value: Any) -> float:
    """Convert scalar float or detached Tensor to Python float."""
    return float(value.detach().item()) if isinstance(value, Tensor) else float(value)


@METRICS.register("reinforce_telemetry")
class ReinforceTelemetryMetric(Metric):
    """Accumulates REINFORCE++/RLOO telemetry keys and returns ``{}`` when absent."""

    def __init__(self) -> None:
        """Initialize running sums and sample count."""
        self._sums: dict[str, float] = {
            "reinforce/loss": 0.0,
            "reinforce/kl": 0.0,
            "reinforce/mean_reward": 0.0,
            "reinforce/adv_std": 0.0,
            "reinforce/clip_frac": 0.0,
        }
        self._count = 0

    def update(self, batch_outputs: dict[str, Any]) -> None:
        """Ingest ``reinforce_*`` telemetry keys when present in ``batch_outputs``."""
        raw_loss = batch_outputs.get("reinforce_loss")
        if raw_loss is None:
            return
        self._sums["reinforce/loss"] += _as_float(raw_loss)
        for src_key, dst_key in (
            ("reinforce_kl", "reinforce/kl"),
            ("reinforce_mean_reward", "reinforce/mean_reward"),
            ("reinforce_adv_std", "reinforce/adv_std"),
            ("reinforce_clip_frac", "reinforce/clip_frac"),
        ):
            raw_val = batch_outputs.get(src_key)
            if raw_val is not None:
                self._sums[dst_key] += _as_float(raw_val)
        self._count += 1

    def compute(self) -> dict[str, float]:
        """Return averaged ``reinforce/*`` metrics, or ``{}`` if no updates occurred."""
        if self._count == 0:
            return {}
        n = float(self._count)
        return {key: total / n for key, total in self._sums.items()}

    def reset(self) -> None:
        """Reset all accumulated REINFORCE++/RLOO statistics."""
        for key in self._sums:
            self._sums[key] = 0.0
        self._count = 0
