"""Wall-clock training seconds normalized per N samples (e.g., per 1,000 samples)."""

from typing import Any

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS


@METRICS.register("sample_window_time")
class SampleWindowTime(Metric):
    """Estimates wall-clock seconds to train ``window_samples`` sequences."""

    def __init__(self, window_samples: int = 1000) -> None:
        """Configure sample window size reported in the metric key."""
        if window_samples < 1:
            raise ValueError(f"window_samples must be >= 1, got {window_samples}.")
        self.window_samples = window_samples
        self._samples = 0.0
        self._elapsed_seconds = 0.0

    def update(self, batch_outputs: dict[str, Any]) -> None:
        """Accumulate ``num_samples`` (falling back to ``loss_mask.shape[0]``) and step time."""
        elapsed = batch_outputs.get("step_time_seconds")
        if elapsed is None or float(elapsed) <= 0.0:
            return
        samples = batch_outputs.get("num_samples")
        if samples is None:
            mask = batch_outputs.get("loss_mask")
            samples = int(mask.shape[0]) if mask is not None else 0
        samples_f = float(samples)
        if samples_f <= 0.0:
            return
        self._samples += samples_f
        self._elapsed_seconds += float(elapsed)

    def compute(self) -> dict[str, float]:
        """Return ``{"sys/time_per_<window>_samples_s": seconds}``."""
        if self._samples <= 0.0 or self._elapsed_seconds <= 0.0:
            return {}
        per_window = self._elapsed_seconds * (float(self.window_samples) / self._samples)
        return {f"sys/time_per_{self.window_samples}_samples_s": per_window}

    def reset(self) -> None:
        """Reset sample and elapsed time accumulators."""
        self._samples = 0.0
        self._elapsed_seconds = 0.0
