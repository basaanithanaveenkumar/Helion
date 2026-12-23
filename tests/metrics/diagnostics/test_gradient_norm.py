"""Unit tests for GradientNorm diagnostic metric (docs/specs/llm_pretrain.md §5 M4)."""

import pytest
import torch

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS
from helion.metrics.diagnostics.gradient_norm import GradientNorm


def test_gradient_norm_registry_and_empty_state() -> None:
    """Requirement: M4 METRICS contract — registered as 'gradient_norm'; empty returns {}."""
    assert METRICS.get("gradient_norm") is GradientNorm
    metric = METRICS.build({"type": "gradient_norm"})
    assert isinstance(metric, Metric)
    assert metric.compute() == {}


def test_gradient_norm_total_and_per_layer() -> None:
    """Requirement: M4 GradientNorm — tracks gradient_norm/total and per-layer norms (abs=1e-6)."""
    metric = GradientNorm()
    metric.update(
        {
            "grad_norm": torch.tensor(1.0, dtype=torch.float32),
            "layer_grad_norms": {"layer_0": 0.4, "layer_1": torch.tensor(0.8)},
        }
    )
    metric.update(
        {
            "grad_norm": 3.0,
            "layer_grad_norms": {"layer_0": 0.6, "layer_1": 1.2},
        }
    )
    result = metric.compute()
    assert result["gradient_norm/total"] == pytest.approx(2.0, abs=1e-6)
    assert result["gradient_norm/layer_0"] == pytest.approx(0.5, abs=1e-6)
    assert result["gradient_norm/layer_1"] == pytest.approx(1.0, abs=1e-6)


def test_gradient_norm_missing_key_and_reset() -> None:
    """Requirement: M4 GradientNorm — ignores irrelevant updates and clears on reset."""
    metric = GradientNorm()
    metric.update({"loss": 2.0})
    assert metric.compute() == {}

    metric.update({"grad_norm": 1.25})
    assert metric.compute()["gradient_norm/total"] == pytest.approx(1.25, abs=1e-6)
    metric.reset()
    assert metric.compute() == {}
