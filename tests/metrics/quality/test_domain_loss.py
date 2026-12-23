"""Unit tests for DomainLoss quality metric (docs/specs/llm_pretrain.md §5 M4)."""

import pytest
import torch

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS
from helion.metrics.quality.domain_loss import DomainLoss


def test_domain_loss_registry_and_empty_state() -> None:
    """Requirement: M4 METRICS contract — registered as 'domain_loss'; empty returns {}."""
    assert METRICS.get("domain_loss") is DomainLoss
    metric = METRICS.build({"type": "domain_loss"})
    assert isinstance(metric, Metric)
    assert metric.compute() == {}


def test_domain_loss_masked_per_domain_means() -> None:
    """Requirement: M4 DomainLoss — masked mean loss per domain_id (abs=1e-6)."""
    metric = DomainLoss(domain_names={0: "english", 1: "code", 2: "math"})
    per_token_loss = torch.tensor(
        [
            [1.0, 2.0, 3.0, 99.0],
            [4.0, 6.0, 88.0, 77.0],
        ],
        dtype=torch.float32,
    )
    loss_mask = torch.tensor(
        [
            [1.0, 1.0, 1.0, 0.0],
            [1.0, 1.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    domain_id = torch.tensor([0, 1], dtype=torch.long)
    metric.update(
        {
            "per_token_loss": per_token_loss,
            "loss_mask": loss_mask,
            "domain_id": domain_id,
        }
    )
    result = metric.compute()
    assert result["domain_loss/english"] == pytest.approx(2.0, abs=1e-6)
    assert result["domain_loss/code"] == pytest.approx(5.0, abs=1e-6)
    assert "domain_loss/math" not in result


def test_domain_loss_token_weighted_across_batches_and_reset() -> None:
    """Requirement: M4 DomainLoss — token-weighted accumulation across batches and reset."""
    metric = DomainLoss(domain_names={0: "english"})
    metric.update(
        {
            "per_token_loss": torch.tensor([[1.0, 1.0, 0.0, 0.0]], dtype=torch.float32),
            "loss_mask": torch.tensor([[1.0, 1.0, 0.0, 0.0]], dtype=torch.float32),
            "domain_id": torch.tensor([0], dtype=torch.long),
        }
    )
    metric.update(
        {
            "per_token_loss": torch.tensor([[4.0, 4.0, 4.0, 4.0]], dtype=torch.float32),
            "loss_mask": torch.ones((1, 4), dtype=torch.float32),
            "domain_id": torch.tensor([0], dtype=torch.long),
        }
    )
    # (2 * 1.0 + 4 * 4.0) / 6 = 3.0
    assert metric.compute()["domain_loss/english"] == pytest.approx(3.0, abs=1e-6)
    metric.reset()
    assert metric.compute() == {}


def test_domain_loss_default_fallback_names() -> None:
    """Requirement: M4 DomainLoss — works without explicit domain_names mapping."""
    metric = DomainLoss()
    metric.update(
        {
            "per_token_loss": torch.tensor([[2.0, 4.0]], dtype=torch.float32),
            "domain_id": torch.tensor([3], dtype=torch.long),
        }
    )
    result = metric.compute()
    assert len(result) == 1
    key, val = next(iter(result.items()))
    assert key.startswith("domain_loss/") and "3" in key
    assert val == pytest.approx(3.0, abs=1e-6)
