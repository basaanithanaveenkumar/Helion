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


def test_expert_load_entropy_norm_share_bounds_and_moe_aux_loss() -> None:
    """Round-3: ExpertLoad reports entropy_norm (1 uniform, 0 one-hot), shares, and aux loss."""
    metric = ExpertLoad(dead_threshold=1e-4)
    uniform = torch.tensor([0.25, 0.25, 0.25, 0.25], dtype=torch.float32)
    metric.update({"expert_load": [uniform], "moe_aux_loss": 0.12})
    metric.update({"expert_load": [uniform], "moe_aux_loss": 0.04})
    res_uniform = metric.compute()
    assert res_uniform["expert_load/entropy_norm"] == pytest.approx(1.0, abs=1e-5)
    assert res_uniform["expert_load/min_share"] == pytest.approx(0.25, abs=1e-5)
    assert res_uniform["expert_load/max_share"] == pytest.approx(0.25, abs=1e-5)
    assert res_uniform["moe/aux_loss"] == pytest.approx(0.08, abs=1e-6)

    metric.reset()
    one_hot = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    metric.update({"expert_load": [one_hot], "moe_aux_loss": torch.tensor(0.25)})
    res_one_hot = metric.compute()
    assert res_one_hot["expert_load/entropy_norm"] == pytest.approx(0.0, abs=1e-6)
    assert res_one_hot["expert_load/min_share"] == pytest.approx(0.0, abs=1e-6)
    assert res_one_hot["expert_load/max_share"] == pytest.approx(1.0, abs=1e-6)
    assert res_one_hot["moe/aux_loss"] == pytest.approx(0.25, abs=1e-6)

    metric.reset()
    assert metric.compute() == {}
