"""Training token throughput metric (tokens/sec and tokens/GPU-hour)."""

from typing import Any

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS


@METRICS.register("throughput")
class Throughput(Metric):
    """Computes tokens per second and tokens per GPU-hour across steps."""

    def __init__(self, num_gpus: int = 1) -> None:
        """Configure device count used for tokens-per-GPU-hour calculation."""
        if num_gpus < 1:
            raise ValueError(f"num_gpus must be >= 1, got {num_gpus}.")
        self.num_gpus = num_gpus
        self._tokens = 0.0
        self._seconds = 0.0

    def update(self, batch_outputs: dict[str, Any]) -> None:
        """Ingest ``num_tokens`` and ``step_time_seconds``."""
        tokens = batch_outputs.get("num_tokens")
        elapsed = batch_outputs.get("step_time_seconds")
        if tokens is None or elapsed is None:
            return
        elapsed_f = float(elapsed)
        if elapsed_f <= 0.0:
            return
        self._tokens += float(tokens)
        self._seconds += elapsed_f

    def compute(self) -> dict[str, float]:
        """Return ``{"throughput/tokens_per_sec": ..., "throughput/tokens_per_gpu_hour": ...}``."""
        if self._seconds <= 0.0:
            return {}
        tps = self._tokens / self._seconds
        return {
            "throughput/tokens_per_sec": tps,
            "throughput/tokens_per_gpu_hour": tps * 3600.0 / float(self.num_gpus),
        }

    def reset(self) -> None:
        """Reset token and wall-time accumulators."""
        self._tokens = 0.0
        self._seconds = 0.0
