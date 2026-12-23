"""EMA-based loss spike detector diagnostic metric."""

import math
from typing import Any

from torch import Tensor

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS


def _as_float(value: float | int | Tensor) -> float:
    return float(value.detach().item()) if isinstance(value, Tensor) else float(value)


@METRICS.register("loss_spike")
class LossSpike(Metric):
    """Detects steps where finite loss exceeds ``spike_factor * ema_loss``."""

    reset_on_collect: bool = False

    def __init__(
        self,
        spike_factor: float = 3.0,
        ema_decay: float = 0.95,
        warmup_steps: int = 5,
    ) -> None:
        """Validate and store spike threshold, EMA decay, and warmup length."""
        if spike_factor <= 1.0:
            raise ValueError(f"spike_factor must be > 1.0, got {spike_factor}.")
        if not 0.0 < ema_decay < 1.0:
            raise ValueError(f"ema_decay must be in (0, 1), got {ema_decay}.")
        if warmup_steps < 1:
            raise ValueError(f"warmup_steps must be >= 1, got {warmup_steps}.")
        self.spike_factor = spike_factor
        self.ema_decay = ema_decay
        self.warmup_steps = warmup_steps
        self._ema: float | None = None
        self._steps = 0
        self._last_spike = 0.0
        self._spike_count = 0

    def update(self, batch_outputs: dict[str, Any]) -> None:
        """Ingest scalar ``loss`` and update EMA and spike counters."""
        if "loss" not in batch_outputs or batch_outputs["loss"] is None:
            return
        loss_val = _as_float(batch_outputs["loss"])
        if not math.isfinite(loss_val):
            return
        self._steps += 1
        if self._ema is None:
            self._ema = loss_val
            self._last_spike = 0.0
            return
        is_spike = self._steps > self.warmup_steps and loss_val > self.spike_factor * self._ema
        if is_spike:
            self._last_spike = 1.0
            self._spike_count += 1
        else:
            self._last_spike = 0.0
            # Only blend non-spike steps into the EMA baseline so a spike doesn't mask the next.
            self._ema = self.ema_decay * self._ema + (1.0 - self.ema_decay) * loss_val

    def compute(self) -> dict[str, float]:
        """Return ``{"loss_spike": 0.0|1.0, "loss_spike_count": float(count)}``."""
        return {"loss_spike": self._last_spike, "loss_spike_count": float(self._spike_count)}

    def reset(self) -> None:
        """Reset EMA, step count, and spike counters."""
        self._ema = None
        self._steps = 0
        self._last_spike = 0.0
        self._spike_count = 0
