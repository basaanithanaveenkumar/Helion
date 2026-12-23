"""Unit tests for UpdateToWeightRatio diagnostic metric (docs/specs/llm_pretrain.md §5 M4)."""

import math

import pytest
import torch

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS
from helion.metrics.diagnostics.update_to_weight_ratio import UpdateToWeightRatio


def test_update_to_weight_ratio_registry_and_empty() -> None:
    """Requirement: M4 METRICS contract — registered as 'update_to_weight_ratio'."""
    assert METRICS.get("update_to_weight_ratio") is UpdateToWeightRatio
    metric = METRICS.build({"type": "update_to_weight_ratio"})
    assert isinstance(metric, Metric)
    assert metric.compute() == {}


def test_update_to_weight_ratio_direct_and_norm_pair() -> None:
    """Requirement: M4 UpdateToWeightRatio — computes ||delta_w|| / ||w|| mean (rel=1e-6)."""
    metric = UpdateToWeightRatio()
    metric.update({"update_to_weight_ratio": 1e-3})
    metric.update(
        {
            "update_norm": torch.tensor(0.03, dtype=torch.float32),
            "weight_norm": torch.tensor(10.0, dtype=torch.float32),
        }
    )
    # Mean of 0.001 and 0.003 = 0.002
    assert metric.compute()["update_to_weight_ratio"] == pytest.approx(2e-3, rel=1e-6)


def test_update_to_weight_ratio_zero_weight_norm_guard_and_reset() -> None:
    """Requirement: M4 UpdateToWeightRatio — zero weight_norm is finite; reset clears."""
    metric = UpdateToWeightRatio()
    metric.update({"update_norm": 0.05, "weight_norm": 0.0})
    result = metric.compute()
    for val in result.values():
        assert math.isfinite(val)

    metric.reset()
    assert metric.compute() == {}
