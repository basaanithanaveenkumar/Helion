"""Unit tests for MtpQualityMetric (Section 10 blind spec verification)."""

import math
import warnings

import pytest
import torch

from helion.core.registry import METRICS
from helion.metrics.quality.mtp_quality_metric import MtpQualityMetric


def test_registered_in_metrics() -> None:
    """Req 4: MtpQualityMetric is registered in METRICS under 'mtp_quality'."""
    assert METRICS.get("mtp_quality") is MtpQualityMetric


def test_empty_and_non_mtp_updates_return_empty_dict() -> None:
    """Req 4: Absent, None, or empty mtp_per_offset_loss returns {} even with main_loss/bytes."""
    metric = MtpQualityMetric()
    assert metric.compute() == {}

    metric.update({"main_loss": 2.0, "num_tokens": 16, "num_bytes": 64})
    assert metric.compute() == {}

    metric.update({"mtp_per_offset_loss": None, "main_loss": 2.0, "num_tokens": 16})
    assert metric.compute() == {}

    metric.update({"mtp_per_offset_loss": {}, "main_loss": 2.0, "num_tokens": 16, "num_bytes": 64})
    assert metric.compute() == {}


def test_exact_formulas_for_loss_ppl_ratio_and_bpb() -> None:
    """Req 4: Computes exact offset_loss, offset_perplexity, loss_ce, ppl, ratio, and bpb."""
    metric = MtpQualityMetric()
    metric.update(
        {
            "mtp_per_offset_loss": {2: 2.0, 3: 3.0},
            "main_loss": 2.0,
            "num_tokens": 16,
            "num_bytes": 64,
        }
    )
    out = metric.compute()

    assert out["mtp/offset_loss/2"] == pytest.approx(2.0)
    assert out["mtp/offset_loss/3"] == pytest.approx(3.0)
    assert out["mtp/offset_perplexity/2"] == pytest.approx(math.exp(2.0))
    assert out["mtp/offset_perplexity/3"] == pytest.approx(math.exp(3.0))
    assert out["mtp/loss_ce"] == pytest.approx(2.5)
    assert out["mtp/perplexity"] == pytest.approx(math.exp(2.5))
    assert out["mtp/loss_ratio"] == pytest.approx(1.25)
    assert out["mtp/bits_per_byte"] == pytest.approx(2.5 / ((64.0 / 16.0) * math.log(2.0)))


def test_requires_grad_tensors_emit_no_user_warnings() -> None:
    """Req 4: Tensor inputs with requires_grad=True produce zero UserWarnings."""
    metric = MtpQualityMetric()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        metric.update(
            {
                "mtp_per_offset_loss": {
                    2: torch.tensor(1.5, requires_grad=True),
                    3: torch.tensor(2.5, requires_grad=True),
                },
                "main_loss": torch.tensor(2.0, requires_grad=True),
                "num_tokens": 8,
                "num_bytes": 32,
            }
        )
    assert [w for w in caught if issubclass(w.category, UserWarning)] == []
    assert metric.compute()["mtp/loss_ce"] == pytest.approx(2.0)


def test_omits_bpb_when_num_bytes_zero_and_reset_clears_state() -> None:
    """Req 4: Omits mtp/bits_per_byte when num_bytes == 0; reset() clears all state."""
    metric = MtpQualityMetric()
    metric.update(
        {
            "mtp_per_offset_loss": {2: 2.0},
            "main_loss": 2.0,
            "num_tokens": 16,
            "num_bytes": 0,
        }
    )
    out = metric.compute()
    assert "mtp/bits_per_byte" not in out
    assert out["mtp/loss_ce"] == pytest.approx(2.0)

    metric.reset()
    assert metric.compute() == {}
