"""Unit tests for ContextPositionLoss metric."""

import pytest
import torch

from helion.core.registry import METRICS
from helion.metrics.quality.context_position_loss import ContextPositionLoss


def test_context_position_loss_buckets_and_reset() -> None:
    """ContextPositionLoss registers in METRICS and aggregates masked bucket means."""
    assert METRICS.get("context_position_loss") is ContextPositionLoss
    metric = ContextPositionLoss()
    # 5000 positions covers 0_512, 512_2k, 2k_4k, and partial 4k_8k.
    per_token = torch.zeros(1, 5000)
    per_token[:, :512] = 1.0
    per_token[:, 512:2048] = 2.0
    per_token[:, 2048:4096] = 3.0
    per_token[:, 4096:5000] = 4.0
    metric.update({"per_token_loss": per_token})
    res = metric.compute()
    assert res["pos_loss/0_512"] == pytest.approx(1.0)
    assert res["pos_loss/512_2k"] == pytest.approx(2.0)
    assert res["pos_loss/2k_4k"] == pytest.approx(3.0)
    assert res["pos_loss/4k_8k"] == pytest.approx(4.0)
    metric.reset()
    assert metric.compute() == {}
