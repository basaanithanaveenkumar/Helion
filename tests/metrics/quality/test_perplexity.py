"""Unit tests for Perplexity quality metric (docs/specs/llm_pretrain.md §5 M4)."""

import math

import pytest
import torch

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS
from helion.metrics.quality.perplexity import Perplexity


def test_perplexity_registry_and_empty_state() -> None:
    """Requirement: M4 METRICS contract — registered as 'perplexity', empty compute is {}."""
    assert METRICS.get("perplexity") is Perplexity
    metric = METRICS.build({"type": "perplexity"})
    assert isinstance(metric, Metric)
    assert metric.compute() == {}


def test_perplexity_unweighted_and_tensor_inputs() -> None:
    """Requirement: M4 Perplexity contract — exp(mean_loss) across steps (rel=1e-6)."""
    metric = Perplexity()
    metric.update({"loss": 1.0})
    metric.update({"loss": torch.tensor(3.0, dtype=torch.float32)})
    result = metric.compute()
    assert result["perplexity"] == pytest.approx(math.exp(2.0), rel=1e-6)


def test_perplexity_token_weighted_accumulation() -> None:
    """Requirement: M4 Perplexity contract — loss weighted by num_tokens (rel=1e-6)."""
    metric = Perplexity()
    metric.update({"loss": 1.0, "num_tokens": 10})
    metric.update({"loss": 4.0, "num_tokens": 20})
    # Weighted mean = (1.0 * 10 + 4.0 * 20) / 30 = 3.0
    result = metric.compute()
    assert result["perplexity"] == pytest.approx(math.exp(3.0), rel=1e-6)


def test_perplexity_overflow_clamp_and_missing_keys() -> None:
    """Requirement: M4 Perplexity contract — max_exponent prevents overflow; missing loss no-op."""
    metric = Perplexity(max_exponent=12.0)
    metric.update({"other_key": 5.0})
    assert metric.compute() == {}

    metric.update({"loss": 500.0, "num_tokens": 4})
    result = metric.compute()
    assert math.isfinite(result["perplexity"])
    assert result["perplexity"] == pytest.approx(math.exp(12.0), rel=1e-6)


def test_perplexity_reset_clears_accumulators() -> None:
    """Requirement: M4 Perplexity contract — reset clears accumulated loss and token count."""
    metric = Perplexity()
    metric.update({"loss": 2.5, "num_tokens": 16})
    assert "perplexity" in metric.compute()
    metric.reset()
    assert metric.compute() == {}
    metric.update({"loss": 0.5, "num_tokens": 8})
    assert metric.compute()["perplexity"] == pytest.approx(math.exp(0.5), rel=1e-6)


def test_perplexity_prefers_main_loss_and_falls_back_to_loss() -> None:
    """Perplexity prefers main_loss over total loss so auxiliary losses do not skew PPL."""
    metric = Perplexity()
    metric.update({"main_loss": 2.0, "loss": 3.5, "num_tokens": 16})
    assert metric.compute()["perplexity"] == pytest.approx(math.exp(2.0), rel=1e-6)

    metric.reset()
    metric.update({"main_loss": None, "loss": 1.5, "num_tokens": 10})
    metric.update({"loss": 2.5, "num_tokens": 10})
    assert metric.compute()["perplexity"] == pytest.approx(math.exp(2.0), rel=1e-6)
