"""Quality metric tracking GRPO loss, KL divergence, rewards, pass rate, and loop depth."""

import math
from typing import Any

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS

_METRIC_KEYS: tuple[tuple[str, str], ...] = (
    ("loss", "grpo/loss"),
    ("kl", "grpo/kl"),
    ("mean_reward", "grpo/mean_reward"),
    ("ema_pass_rate", "grpo/ema_pass_rate"),
    ("active_loops", "grpo/active_loops"),
)


@METRICS.register("grpo_metrics")
class GrpoMetrics(Metric):
    """Accumulates finite scalar means for online GRPO/RLVR training diagnostics."""

    def __init__(self) -> None:
        """Initialize per-metric sums and observation counts."""
        self._sums: dict[str, float] = {}
        self._counts: dict[str, int] = {}

    def update(self, batch_outputs: dict[str, Any]) -> None:
        """Ingest finite GRPO scalars from one step output dictionary."""
        for src_key, dst_key in _METRIC_KEYS:
            value = batch_outputs.get(src_key)
            if value is None:
                continue
            scalar = float(value)
            if not math.isfinite(scalar):
                continue
            self._sums[dst_key] = self._sums.get(dst_key, 0.0) + scalar
            self._counts[dst_key] = self._counts.get(dst_key, 0) + 1

    def compute(self) -> dict[str, float]:
        """Return averaged ``grpo/*`` metrics for all populated keys."""
        return {
            key: self._sums[key] / float(count)
            for key, count in self._counts.items()
            if count > 0
        }

    def reset(self) -> None:
        """Clear accumulated sums and counts."""
        self._sums.clear()
        self._counts.clear()
