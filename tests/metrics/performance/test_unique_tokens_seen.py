"""Unit tests for UniqueTokensSeen performance metric."""

import pytest
import torch

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS
from helion.metrics.performance.unique_tokens_seen import UniqueTokensSeen


def test_unique_tokens_seen_registry_and_cumulative_flag() -> None:
    """Registered in METRICS under 'unique_tokens_seen' with reset_on_collect=False."""
    assert METRICS.get("unique_tokens_seen") is UniqueTokensSeen
    metric = METRICS.build({"type": "unique_tokens_seen"})
    assert isinstance(metric, Metric)
    assert metric.reset_on_collect is False
    assert metric.compute() == {"unique_tokens_seen": 0.0}


def test_unique_tokens_seen_uncapped_without_dataset_unique_tokens() -> None:
    """Accumulates num_tokens uncapped when dataset_unique_tokens is absent."""
    metric = UniqueTokensSeen()
    metric.update({"num_tokens": 128})
    metric.update({"num_tokens": torch.tensor(256)})
    metric.update({"irrelevant": 10})
    assert metric.compute()["unique_tokens_seen"] == pytest.approx(384.0, abs=1e-6)


def test_unique_tokens_seen_caps_at_dataset_unique_tokens() -> None:
    """Caps cumulative unique tokens at dataset_unique_tokens once exceeded."""
    metric = UniqueTokensSeen()
    metric.update({"num_tokens": 100, "dataset_unique_tokens": 250})
    assert metric.compute()["unique_tokens_seen"] == pytest.approx(100.0, abs=1e-6)

    metric.update({"num_tokens": 200, "dataset_unique_tokens": 250})
    assert metric.compute()["unique_tokens_seen"] == pytest.approx(250.0, abs=1e-6)

    metric.update({"num_tokens": 50})
    assert metric.compute()["unique_tokens_seen"] == pytest.approx(250.0, abs=1e-6)


def test_unique_tokens_seen_reset_clears_total_and_cap() -> None:
    """reset() clears both accumulated total and dataset cap."""
    metric = UniqueTokensSeen()
    metric.update({"num_tokens": 300, "dataset_unique_tokens": 200})
    assert metric.compute()["unique_tokens_seen"] == pytest.approx(200.0, abs=1e-6)

    metric.reset()
    assert metric.compute()["unique_tokens_seen"] == pytest.approx(0.0, abs=1e-6)

    # After reset, previous cap must not apply when dataset_unique_tokens is absent.
    metric.update({"num_tokens": 350})
    assert metric.compute()["unique_tokens_seen"] == pytest.approx(350.0, abs=1e-6)
