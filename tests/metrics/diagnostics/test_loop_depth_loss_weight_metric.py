"""Unit tests for LoopDepthLossWeightMetric diagnostic metric."""

import warnings

import pytest
import torch

from helion.core.registry import METRICS
from helion.metrics.diagnostics.loop_depth_loss_weight_metric import (
    LoopDepthLossWeightMetric,
)


def test_registry_and_empty_or_none_compute() -> None:
    """Requirement: Registered in METRICS; returns {} when never updated or only None seen."""
    assert METRICS.get("loop_depth_loss_weight") is LoopDepthLossWeightMetric
    metric = LoopDepthLossWeightMetric()
    assert metric.compute() == {}

    metric.update({})
    metric.update({"loop_depth_loss_weight": None})
    assert metric.compute() == {}


def test_update_compute_and_default_max() -> None:
    """Requirement: Accumulates mean/max and defaults max to mean when omitted."""
    metric = LoopDepthLossWeightMetric()
    metric.update({"loop_depth_loss_weight": 1.2})
    metric.update({"loop_depth_loss_weight": 1.6, "loop_depth_loss_weight_max": 1.8})

    result = metric.compute()
    assert result["loop_depth_loss_weight/mean"] == pytest.approx(1.4)
    assert result["loop_depth_loss_weight/max"] == pytest.approx(1.8)


def test_tensor_inputs_with_requires_grad_emit_no_warnings() -> None:
    """Requirement: Detaches Tensor inputs so requires_grad=True emits zero UserWarnings."""
    metric = LoopDepthLossWeightMetric()
    mean_t = torch.tensor(1.3, requires_grad=True)
    max_t = torch.tensor(1.7, requires_grad=True)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        metric.update(
            {
                "loop_depth_loss_weight": mean_t,
                "loop_depth_loss_weight_max": max_t,
            }
        )

    assert len(caught) == 0
    result = metric.compute()
    assert result["loop_depth_loss_weight/mean"] == pytest.approx(1.3)
    assert result["loop_depth_loss_weight/max"] == pytest.approx(1.7)


def test_reset_clears_state() -> None:
    """Requirement: reset() clears all accumulated state so compute() returns {}."""
    metric = LoopDepthLossWeightMetric()
    metric.update({"loop_depth_loss_weight": 1.5, "loop_depth_loss_weight_max": 1.8})
    assert metric.compute() != {}

    metric.reset()
    assert metric.compute() == {}
