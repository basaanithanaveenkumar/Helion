"""Unit tests for TokensSeen performance metric (docs/specs/llm_pretrain.md §5 M4)."""

import pytest
import torch

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS
from helion.metrics.performance.tokens_seen import TokensSeen


def test_tokens_seen_registry_and_cumulative_flag() -> None:
    """Requirement: M4 METRICS contract — registered as 'tokens_seen', reset_on_collect is False."""
    assert METRICS.get("tokens_seen") is TokensSeen
    metric = METRICS.build({"type": "tokens_seen"})
    assert isinstance(metric, Metric)
    assert metric.reset_on_collect is False
    assert metric.compute() == {"tokens_seen": 0.0}


def test_tokens_seen_cumulative_sum_and_reset() -> None:
    """Requirement: M4 TokensSeen — accumulates non-pad token counts across steps (abs=1e-6)."""
    metric = TokensSeen()
    metric.update({"num_tokens": 128})
    metric.update({"num_tokens": torch.tensor(256)})
    metric.update({"irrelevant": 10})
    assert metric.compute()["tokens_seen"] == pytest.approx(384.0, abs=1e-6)

    metric.reset()
    assert metric.compute()["tokens_seen"] == pytest.approx(0.0, abs=1e-6)
