"""Elapsed wall-clock seconds accumulated across a configurable step window."""

from typing import Any

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS


@METRICS.register("step_window_time")
class StepWindowTime(Metric):
    """Accumulates ``step_time_seconds`` across a window (e.g., every 2,000 steps)."""

    def __init__(self, window_steps: int = 2000) -> None:
        """Configure the step window label reported in the metric key."""
        if window_steps < 1:
            raise ValueError(f"window_steps must be >= 1, got {window_steps}.")
        self.window_steps = window_steps
        self._elapsed_seconds = 0.0

    def update(self, batch_outputs: dict[str, Any]) -> None:
        """Accumulate ``step_time_seconds`` when present and positive."""
        elapsed = batch_outputs.get("step_time_seconds")
        if elapsed is None:
            return
        elapsed_f = float(elapsed)
        if elapsed_f > 0.0:
            self._elapsed_seconds += elapsed_f

    def compute(self) -> dict[str, float]:
        """Return ``{"sys/time_per_<window>_steps_s": elapsed_seconds}``."""
        if self._elapsed_seconds <= 0.0:
            return {}
        return {f"sys/time_per_{self.window_steps}_steps_s": self._elapsed_seconds}

    def reset(self) -> None:
        """Reset elapsed window timer after reporting."""
        self._elapsed_seconds = 0.0
