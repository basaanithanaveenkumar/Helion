"""Binding between a registered Metric instance and its console/TensorBoard schedule."""

from dataclasses import dataclass

from helion.core.interfaces.metric import Metric


@dataclass(frozen=True)
class MetricSlot:
    """Associates one ``Metric`` instance with its logging flags and interval."""

    metric: Metric
    log_console: bool
    log_tensorboard: bool
    every_n_steps: int
