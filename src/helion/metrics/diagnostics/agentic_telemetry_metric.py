"""Diagnostic metric tracking multi-turn Search-R1 agentic RL telemetry."""

from typing import Any

from torch import Tensor

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS

_KEY_MAP: tuple[tuple[str, str], ...] = (
    ("agentic_loss", "agentic/loss"),
    ("agentic_success_rate", "agentic/success_rate"),
    ("agentic_turns_mean", "agentic/turns_mean"),
    ("agentic_obs_masked_frac", "agentic/obs_masked_frac"),
    ("agentic_tool_call_rate", "agentic/tool_call_rate"),
    ("agentic_kl", "agentic/kl"),
)


def _as_float(value: Any) -> float:
    """Convert scalar float or detached Tensor to Python float."""
    return float(value.detach().item()) if isinstance(value, Tensor) else float(value)


@METRICS.register("agentic_telemetry")
class AgenticTelemetryMetric(Metric):
    """Accumulates ``agentic/*`` RL telemetry metrics across updates."""

    def __init__(self) -> None:
        """Initialize running sums and sample counts."""
        self._sums: dict[str, float] = {}
        self._counts: dict[str, int] = {}

    def update(self, batch_outputs: dict[str, Any]) -> None:
        """Ingest ``agentic_*`` keys when present in ``batch_outputs``."""
        for src_key, dst_key in _KEY_MAP:
            raw = batch_outputs.get(src_key)
            if raw is None:
                continue
            self._sums[dst_key] = self._sums.get(dst_key, 0.0) + _as_float(raw)
            self._counts[dst_key] = self._counts.get(dst_key, 0) + 1

    def compute(self) -> dict[str, float]:
        """Return averaged ``agentic/*`` metrics, or ``{}`` when no samples ingested."""
        return {key: total / float(self._counts[key]) for key, total in self._sums.items()}

    def reset(self) -> None:
        """Reset all accumulated agentic RL diagnostic statistics."""
        self._sums.clear()
        self._counts.clear()
