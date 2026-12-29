"""Unit tests for NextTokenErrorRate quality metric (docs/specs/llm_pretrain.md §5 M4)."""

import pytest
import torch

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS
from helion.metrics.quality.next_token_error_rate import NextTokenErrorRate


def test_error_rate_registry_and_empty_state() -> None:
    """Requirement: M4 METRICS contract — registered as 'next_token_error_rate'."""
    assert METRICS.get("next_token_error_rate") is NextTokenErrorRate
    metric = METRICS.build({"type": "next_token_error_rate"})
    assert isinstance(metric, Metric)
    assert metric.compute() == {}


def test_error_rate_from_logits_and_labels() -> None:
    """Requirement: M4 NextTokenErrorRate — top-1 error fraction on active tokens (abs=1e-6)."""
    metric = NextTokenErrorRate(ignore_index=-100)
    # Predictions argmax: [[0, 1, 2, 1]]
    logits = torch.tensor(
        [[[5.0, 1.0, 0.0], [0.0, 4.0, 1.0], [0.0, 1.0, 3.0], [0.0, 2.0, 1.0]]],
        dtype=torch.float32,
    )
    # Labels: pos 0 right (0), pos 1 wrong (2), pos 2 wrong (0), pos 3 wrong (2) -> 3/4 errors
    labels = torch.tensor([[0, 2, 0, 2]], dtype=torch.long)
    metric.update({"logits": logits, "labels": labels})
    assert metric.compute()["next_token_error_rate"] == pytest.approx(0.75, abs=1e-6)


def test_error_rate_respects_ignore_index_and_loss_mask() -> None:
    """Requirement: M4 NextTokenErrorRate — ignores ignore_index and zero loss_mask tokens."""
    metric = NextTokenErrorRate(ignore_index=-100)
    logits = torch.tensor(
        [[[4.0, 0.0], [4.0, 0.0], [4.0, 0.0], [4.0, 0.0]]],
        dtype=torch.float32,
    )
    # Argmax is [0, 0, 0, 0]. Labels: pos 0 right, pos 1 wrong, pos 2 ignored, pos 3 masked out.
    labels = torch.tensor([[0, 1, -100, 1]], dtype=torch.long)
    loss_mask = torch.tensor([[1.0, 1.0, 1.0, 0.0]], dtype=torch.float32)
    metric.update({"logits": logits, "labels": labels, "loss_mask": loss_mask})
    assert metric.compute()["next_token_error_rate"] == pytest.approx(0.5, abs=1e-6)


def test_error_rate_all_ignored_returns_empty() -> None:
    """Requirement: M4 NextTokenErrorRate — returns {} when all target tokens are ignored."""
    metric = NextTokenErrorRate(ignore_index=-100)
    logits = torch.zeros((1, 3, 4), dtype=torch.float32)
    labels = torch.full((1, 3), -100, dtype=torch.long)
    metric.update({"logits": logits, "labels": labels})
    assert metric.compute() == {}


def test_error_rate_precomputed_counts_and_reset() -> None:
    """Requirement: M4 NextTokenErrorRate — accumulates num_errors/num_tokens and resets."""
    metric = NextTokenErrorRate()
    metric.update({"num_errors": 2, "num_tokens": 8})
    metric.update({"num_errors": 4, "num_tokens": 16})
    assert metric.compute()["next_token_error_rate"] == pytest.approx(6.0 / 24.0, abs=1e-6)
    metric.reset()
    assert metric.compute() == {}


def test_error_rate_ignores_unknown_error_count() -> None:
    """num_errors=None (fused CE without logits) is skipped, not counted as zero errors."""
    metric = NextTokenErrorRate()
    metric.update({"num_errors": None, "num_tokens": 100})
    assert metric.compute() == {}
    metric.update({"num_errors": 5, "num_tokens": 100})
    assert metric.compute() == {"next_token_error_rate": pytest.approx(0.05)}
