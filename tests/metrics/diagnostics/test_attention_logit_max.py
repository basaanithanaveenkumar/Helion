"""Unit tests for AttentionLogitMax diagnostic metric (docs/specs/llm_pretrain.md §5 M4)."""

import pytest
import torch

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS
from helion.metrics.diagnostics.attention_logit_max import AttentionLogitMax


def test_attention_logit_max_registry_and_empty() -> None:
    """Requirement: M4 METRICS contract — registered as 'attention_logit_max'; empty is {}."""
    assert METRICS.get("attention_logit_max") is AttentionLogitMax
    metric = METRICS.build({"type": "attention_logit_max"})
    assert isinstance(metric, Metric)
    assert metric.compute() == {}


def test_attention_logit_max_per_layer_and_global_maxima() -> None:
    """Requirement: M4 AttentionLogitMax — tracks per-layer and global maxima across steps."""
    metric = AttentionLogitMax()
    metric.update({"attention_logit_max": [torch.tensor(11.0), torch.tensor(27.5)]})
    metric.update({"attention_logit_max": [torch.tensor(18.0), torch.tensor(19.0)]})

    result = metric.compute()
    assert result["attention_logit_max/layer_0"] == pytest.approx(18.0, abs=1e-6)
    assert result["attention_logit_max/layer_1"] == pytest.approx(27.5, abs=1e-6)
    assert result["attention_logit_max/global"] == pytest.approx(27.5, abs=1e-6)


def test_attention_logit_max_scalar_input_and_reset() -> None:
    """Requirement: M4 AttentionLogitMax — accepts single float scalar and clears on reset."""
    metric = AttentionLogitMax()
    metric.update({"attention_logit_max": 14.25})
    metric.update({"attention_logit_max": 9.0})
    assert metric.compute()["attention_logit_max/global"] == pytest.approx(14.25, abs=1e-6)
    metric.reset()
    assert metric.compute() == {}
