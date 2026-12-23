"""Unit tests for ExpertLoad MoE diagnostic metric (docs/specs/llm_pretrain.md §5 M4)."""

import pytest
import torch

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS
from helion.metrics.diagnostics.expert_load import ExpertLoad


def test_expert_load_registry_and_dense_noop() -> None:
    """Requirement: M4 METRICS contract — registered as 'expert_load'; empty list returns {}."""
    assert METRICS.get("expert_load") is ExpertLoad
    metric = METRICS.build({"type": "expert_load"})
    assert isinstance(metric, Metric)
    assert metric.compute() == {}

    metric.update({"expert_load": []})
    assert metric.compute() == {}


def test_expert_load_balanced_routing() -> None:
    """Requirement: M4 ExpertLoad — uniform routing gives imbalance=1.0 and dead_experts=0.0."""
    metric = ExpertLoad(dead_threshold=1e-4)
    balanced = torch.tensor([0.25, 0.25, 0.25, 0.25], dtype=torch.float32)
    metric.update({"expert_load": [balanced]})
    result = metric.compute()
    assert result["expert_load/imbalance"] == pytest.approx(1.0, abs=1e-5)
    assert result["expert_load/dead_experts"] == pytest.approx(0.0, abs=1e-6)


def test_expert_load_imbalanced_with_dead_experts_and_reset() -> None:
    """Requirement: M4 ExpertLoad — max/mean ratio and dead count below dead_threshold."""
    metric = ExpertLoad(dead_threshold=1e-3)
    # 4 experts: loads [0.70, 0.30, 0.0, 0.0] -> mean=0.25, max/mean=2.8, dead=2
    skewed = torch.tensor([0.70, 0.30, 0.0, 0.0], dtype=torch.float32)
    metric.update({"expert_load": [skewed]})
    result = metric.compute()
    assert result["expert_load/imbalance"] == pytest.approx(2.8, abs=1e-5)
    assert result["expert_load/dead_experts"] == pytest.approx(2.0, abs=1e-6)

    metric.reset()
    assert metric.compute() == {}
