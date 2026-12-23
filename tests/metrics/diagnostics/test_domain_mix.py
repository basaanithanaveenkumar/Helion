"""Unit tests for DomainMix diagnostic metric (docs/specs/llm_pretrain.md §5 M4)."""

import pytest
import torch

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS
from helion.metrics.diagnostics.domain_mix import DomainMix


def test_domain_mix_registry_and_empty() -> None:
    """Requirement: M4 METRICS contract — registered as 'domain_mix'; empty returns {}."""
    assert METRICS.get("domain_mix") is DomainMix
    metric = METRICS.build({"type": "domain_mix"})
    assert isinstance(metric, Metric)
    assert metric.compute() == {}


def test_domain_mix_token_fractions_sum_to_one() -> None:
    """Requirement: M4 DomainMix — fractions weighted by loss_mask sum to 1.0 (abs=1e-6)."""
    metric = DomainMix(domain_names={0: "english", 1: "code", 2: "math"})
    domain_id = torch.tensor([0, 1, 2], dtype=torch.long)
    # Non-pad counts: english=4, code=3, math=1 -> total=8
    loss_mask = torch.tensor(
        [
            [1.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    metric.update({"domain_id": domain_id, "loss_mask": loss_mask})
    result = metric.compute()
    assert result["domain_mix/english"] == pytest.approx(0.5, abs=1e-6)
    assert result["domain_mix/code"] == pytest.approx(0.375, abs=1e-6)
    assert result["domain_mix/math"] == pytest.approx(0.125, abs=1e-6)
    assert sum(result.values()) == pytest.approx(1.0, abs=1e-6)


def test_domain_mix_without_loss_mask_and_reset() -> None:
    """Requirement: M4 DomainMix — falls back to sample counts without loss_mask; reset clears."""
    metric = DomainMix(domain_names={0: "english", 1: "code"})
    metric.update({"domain_id": torch.tensor([0, 0, 0, 1], dtype=torch.long)})
    result = metric.compute()
    assert result["domain_mix/english"] == pytest.approx(0.75, abs=1e-6)
    assert result["domain_mix/code"] == pytest.approx(0.25, abs=1e-6)
    metric.reset()
    assert metric.compute() == {}
