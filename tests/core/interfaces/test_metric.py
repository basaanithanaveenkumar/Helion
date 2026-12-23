"""Unit tests for Metric abstract base interface (Section 9.2 & core interfaces)."""

from typing import Any

import pytest

from helion.core.interfaces.metric import Metric


class _IncompleteMetric(Metric):
    """Subclass missing reset() to verify ABC enforcement."""

    def update(self, batch_outputs: dict[str, Any]) -> None:
        pass

    def compute(self) -> dict[str, float]:
        return {}


class _RunningMeanMetric(Metric):
    """Concrete Metric accumulating scalar values across updates."""

    def __init__(self) -> None:
        self._total = 0.0
        self._count = 0

    def update(self, batch_outputs: dict[str, Any]) -> None:
        self._total += float(batch_outputs["value"])
        self._count += 1

    def compute(self) -> dict[str, float]:
        mean = self._total / self._count if self._count > 0 else 0.0
        return {"mean_value": mean}

    def reset(self) -> None:
        self._total = 0.0
        self._count = 0


class _CumulativeMetric(_RunningMeanMetric):
    """Concrete Metric opting out of automatic reset on collection."""

    reset_on_collect: bool = False


def test_metric_abc_cannot_be_instantiated_directly() -> None:
    """Requirement: core Metric ABC — direct or partial instantiation raises TypeError."""
    with pytest.raises(TypeError):
        Metric()  # type: ignore[abstract]

    with pytest.raises(TypeError):
        _IncompleteMetric()  # type: ignore[abstract]


def test_concrete_metric_lifecycle_and_reset_on_collect() -> None:
    """Requirement: core Metric ABC — concrete subclass supports update/compute/reset."""
    metric = _RunningMeanMetric()
    assert metric.reset_on_collect is True
    assert metric.compute() == {"mean_value": 0.0}

    metric.update({"value": 2.0})
    metric.update({"value": 6.0})
    assert metric.compute() == {"mean_value": pytest.approx(4.0, rel=1e-7)}

    metric.reset()
    assert metric.compute() == {"mean_value": 0.0}
    assert _CumulativeMetric().reset_on_collect is False
