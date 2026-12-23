"""Unit tests for the frozen MetricSlot dataclass."""

from dataclasses import FrozenInstanceError
from typing import Any

import pytest

from helion.core.interfaces.metric import Metric
from helion.logging_utils.metric_slot import MetricSlot


class _DummyMetric(Metric):
    """Minimal concrete Metric implementation for testing MetricSlot bindings."""

    def __init__(self) -> None:
        self.total = 0.0

    def update(self, batch_outputs: dict[str, Any]) -> None:
        self.total += float(batch_outputs.get("loss", 0.0))

    def compute(self) -> dict[str, float]:
        return {"dummy": self.total}

    def reset(self) -> None:
        self.total = 0.0


def test_metric_slot_fields_and_frozen_immutability() -> None:
    """MetricSlot stores metric, console/TensorBoard flags, interval, and is frozen."""
    metric = _DummyMetric()
    slot = MetricSlot(
        metric=metric,
        log_console=True,
        log_tensorboard=False,
        every_n_steps=5,
    )
    assert slot.metric is metric
    assert slot.log_console is True
    assert slot.log_tensorboard is False
    assert slot.every_n_steps == 5

    with pytest.raises(FrozenInstanceError):
        slot.every_n_steps = 10  # type: ignore[misc]
