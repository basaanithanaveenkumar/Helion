"""Unit tests for ActivationStats diagnostic metric (docs/specs/llm_pretrain.md §5 M4)."""

import pytest
import torch

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS
from helion.metrics.diagnostics.activation_stats import ActivationStats


def test_activation_stats_registry_and_empty() -> None:
    """Requirement: M4 METRICS contract — registered as 'activation_stats'; empty returns {}."""
    assert METRICS.get("activation_stats") is ActivationStats
    metric = METRICS.build({"type": "activation_stats"})
    assert isinstance(metric, Metric)
    assert metric.compute() == {}


def test_activation_stats_per_layer_and_summary_keys() -> None:
    """Requirement: M4 ActivationStats — emits activation_rms/* and activation_max_over_rms/*."""
    metric = ActivationStats()
    metric.update(
        {
            "act_rms": [torch.tensor(1.0), torch.tensor(3.0)],
            "act_max_over_rms": [torch.tensor(4.0), torch.tensor(8.0)],
        }
    )
    metric.update(
        {
            "act_rms": [torch.tensor(3.0), torch.tensor(5.0)],
            "act_max_over_rms": [torch.tensor(6.0), torch.tensor(10.0)],
        }
    )
    result = metric.compute()
    rms_keys = {k: v for k, v in result.items() if k.startswith("activation_rms/")}
    ratio_keys = {k: v for k, v in result.items() if k.startswith("activation_max_over_rms/")}
    assert len(rms_keys) >= 2
    assert len(ratio_keys) >= 2
    assert rms_keys["activation_rms/layer_0"] == pytest.approx(2.0, abs=1e-6)
    assert rms_keys["activation_rms/layer_1"] == pytest.approx(4.0, abs=1e-6)


def test_activation_stats_reset() -> None:
    """Requirement: M4 ActivationStats — reset clears accumulated per-layer statistics."""
    metric = ActivationStats()
    metric.update({"act_rms": [torch.tensor(1.5)], "act_max_over_rms": [torch.tensor(3.5)]})
    assert metric.compute() != {}
    metric.reset()
    assert metric.compute() == {}
