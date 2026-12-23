"""Unit tests for MtpOffsetLoss quality metric (docs/specs/llm_pretrain.md §5 M4)."""

import pytest
import torch

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS
from helion.metrics.quality.mtp_offset_loss import MtpOffsetLoss


def test_mtp_offset_loss_registry_and_non_mtp_noop() -> None:
    """Requirement: M4 METRICS contract — registered as 'mtp_offset_loss'; non-MTP is {}."""
    assert METRICS.get("mtp_offset_loss") is MtpOffsetLoss
    metric = METRICS.build({"type": "mtp_offset_loss"})
    assert isinstance(metric, Metric)
    assert metric.compute() == {}

    metric.update({"mtp_per_offset_loss": None})
    assert metric.compute() == {}


def test_mtp_offset_loss_accumulates_offsets_and_main_loss() -> None:
    """Requirement: M4 MtpOffsetLoss — averages offset and main losses (abs=1e-6)."""
    metric = MtpOffsetLoss()
    metric.update(
        {
            "mtp_per_offset_loss": {
                1: torch.tensor(2.0, dtype=torch.float32),
                2: torch.tensor(2.6, dtype=torch.float32),
            },
            "main_loss": torch.tensor(1.8, dtype=torch.float32),
        }
    )
    metric.update(
        {
            "mtp_per_offset_loss": {
                1: torch.tensor(3.0, dtype=torch.float32),
                2: torch.tensor(3.4, dtype=torch.float32),
            },
            "main_loss": 2.2,
        }
    )
    result = metric.compute()
    assert result["mtp_offset_loss/1"] == pytest.approx(2.5, abs=1e-6)
    assert result["mtp_offset_loss/2"] == pytest.approx(3.0, abs=1e-6)
    assert result["mtp_main_loss"] == pytest.approx(2.0, abs=1e-6)


def test_mtp_offset_loss_reset() -> None:
    """Requirement: M4 MtpOffsetLoss — reset clears offset and main loss accumulators."""
    metric = MtpOffsetLoss()
    metric.update({"mtp_per_offset_loss": {1: 1.5}, "main_loss": 1.2})
    assert "mtp_offset_loss/1" in metric.compute()
    metric.reset()
    assert metric.compute() == {}
