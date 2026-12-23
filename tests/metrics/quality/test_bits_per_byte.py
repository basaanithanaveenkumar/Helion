"""Unit tests for BitsPerByte quality metric (docs/specs/llm_pretrain.md §5 M4)."""

import math

import pytest
import torch

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS
from helion.metrics.quality.bits_per_byte import BitsPerByte


def test_bpb_registry_and_empty_or_zero_bytes() -> None:
    """Requirement: M4 METRICS contract — registered as 'bits_per_byte'; 0 bytes returns {}."""
    assert METRICS.get("bits_per_byte") is BitsPerByte
    metric = METRICS.build({"type": "bits_per_byte"})
    assert isinstance(metric, Metric)
    assert metric.compute() == {}

    metric.update({"total_nll": 5.0, "num_bytes": 0})
    assert metric.compute() == {}


def test_bpb_from_total_nll_and_bytes() -> None:
    """Requirement: M4 BitsPerByte — total_nll / (total_bytes * ln(2)) (rel=1e-6)."""
    metric = BitsPerByte()
    metric.update({"total_nll": 10.0 * math.log(2.0), "num_bytes": 5})
    assert metric.compute()["bits_per_byte"] == pytest.approx(2.0, rel=1e-6)


def test_bpb_from_loss_num_tokens_and_tensor_bytes() -> None:
    """Requirement: M4 BitsPerByte — computes NLL from loss * num_tokens and tensor num_bytes."""
    metric = BitsPerByte()
    # Batch 1: NLL = (1.5 * ln2) * 8 = 12 * ln2, bytes = 6 + 6 = 12
    metric.update(
        {
            "loss": torch.tensor(1.5 * math.log(2.0), dtype=torch.float32),
            "num_tokens": 8,
            "num_bytes": torch.tensor([6, 6], dtype=torch.long),
        }
    )
    # Batch 2: NLL = (3.0 * ln2) * 4 = 12 * ln2, bytes = 12 -> total NLL = 24*ln2, bytes = 24
    metric.update(
        {
            "loss": 3.0 * math.log(2.0),
            "num_tokens": 4,
            "num_bytes": 12,
        }
    )
    assert metric.compute()["bits_per_byte"] == pytest.approx(1.0, rel=1e-6)


def test_bpb_reset_clears_accumulators() -> None:
    """Requirement: M4 BitsPerByte — reset clears both NLL and byte totals."""
    metric = BitsPerByte()
    metric.update({"total_nll": 4.0 * math.log(2.0), "num_bytes": 2})
    assert metric.compute()["bits_per_byte"] == pytest.approx(2.0, rel=1e-6)
    metric.reset()
    assert metric.compute() == {}
