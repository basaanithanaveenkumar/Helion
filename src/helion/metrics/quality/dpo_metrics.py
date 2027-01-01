"""Quality metric tracking DPO loss, reward margins, accuracy, and SFT NLL anchor."""

import math
from typing import Any

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS

_METRIC_KEYS: tuple[tuple[str, str], ...] = (
    ("loss", "dpo/loss"),
    ("dpo_loss", "dpo/dpo_loss"),
    ("reward_margin", "dpo/reward_margin"),
    ("reward_accuracy", "dpo/reward_accuracy"),
    ("chosen_reward", "dpo/chosen_reward"),
    ("rejected_reward", "dpo/rejected_reward"),
    ("sft_nll", "dpo/sft_nll"),
)


@METRICS.register("dpo_metrics")
class DpoMetrics(Metric):
    """Accumulates finite scalar means for DPO training diagnostics."""

    def __init__(self) -> None:
        """Initialize per-metric sums and observation counts."""
        self._sums: dict[str, float] = {}
        self._counts: dict[str, int] = {}

    def update(self, batch_outputs: dict[str, Any]) -> None:
        """Ingest finite DPO scalars from a step or batch output dictionary."""
        for src_key, dst_key in _METRIC_KEYS:
            val = batch_outputs.get(src_key)
            if val is None:
                continue
            scalar = float(val)
            if not math.isfinite(scalar):
                continue
            self._sums[dst_key] = self._sums.get(dst_key, 0.0) + scalar
            self._counts[dst_key] = self._counts.get(dst_key, 0) + 1

    def compute(self) -> dict[str, float]:
        """Return averaged ``dpo/*`` metrics for all populated keys."""
        return {
            key: self._sums[key] / float(count)
            for key, count in self._counts.items()
            if count > 0
        }

    def reset(self) -> None:
        """Clear accumulated sums and counts."""
        self._sums.clear()
        self._counts.clear()
