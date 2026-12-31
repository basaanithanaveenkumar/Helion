"""Diagnostic metric tracking verifier pass rate, format compliance, and routing telemetry."""

from typing import Any

from torch import Tensor

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS


def _as_float(value: Any) -> float:
    """Convert bool, numeric scalar, or detached Tensor to Python float."""
    if isinstance(value, Tensor):
        return float(value.detach().item())
    return float(value)


@METRICS.register("verifier_telemetry")
class VerifierTelemetryMetric(Metric):
    """Accumulates verifier reward mean, pass rate, format rate, and open-ended fraction."""

    def __init__(self) -> None:
        """Initialize running accumulators for RL verifier diagnostics."""
        self._reward_sum = 0.0
        self._pass_sum = 0.0
        self._format_sum = 0.0
        self._verifiable_sum = 0.0
        self._kl_sum = 0.0
        self._count = 0

    def update(self, batch_outputs: dict[str, Any]) -> None:
        """Ingest verifier keys when present in ``batch_outputs``."""
        raw_reward = batch_outputs.get("reward")
        if raw_reward is None:
            return
        reward = _as_float(raw_reward)
        self._reward_sum += reward
        raw_pass = batch_outputs.get("pass_rate")
        self._pass_sum += _as_float(raw_pass) if raw_pass is not None else float(reward >= 1.0)
        raw_fmt = batch_outputs.get("format_ok")
        self._format_sum += _as_float(raw_fmt) if raw_fmt is not None else 1.0
        raw_ver = batch_outputs.get("is_verifiable")
        self._verifiable_sum += _as_float(raw_ver) if raw_ver is not None else 1.0
        raw_kl = batch_outputs.get("recommended_kl_beta")
        self._kl_sum += _as_float(raw_kl) if raw_kl is not None else 0.0
        self._count += 1

    def compute(self) -> dict[str, float]:
        """Return ``verifier/*`` metrics, or ``{}`` if no verifier samples were recorded."""
        if self._count == 0:
            return {}
        n = float(self._count)
        return {
            "verifier/reward_mean": self._reward_sum / n,
            "verifier/pass_rate": self._pass_sum / n,
            "verifier/format_rate": self._format_sum / n,
            "verifier/verifiable_fraction": self._verifiable_sum / n,
            "verifier/kl_beta_mean": self._kl_sum / n,
        }

    def reset(self) -> None:
        """Reset all accumulated verifier telemetry statistics."""
        self._reward_sum = 0.0
        self._pass_sum = 0.0
        self._format_sum = 0.0
        self._verifiable_sum = 0.0
        self._kl_sum = 0.0
        self._count = 0
