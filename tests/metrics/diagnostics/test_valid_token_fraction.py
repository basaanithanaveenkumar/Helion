"""Unit tests for ValidTokenFraction packing health metric."""

import torch

from helion.core.registry import METRICS
from helion.metrics.diagnostics.valid_token_fraction import ValidTokenFraction


def test_valid_token_fraction_computes_ratio() -> None:
    """Computes share of unmasked tokens across updates."""
    assert METRICS.get("valid_token_fraction") is ValidTokenFraction
    m = ValidTokenFraction()
    assert m.compute() == {}
    m.update({"loss_mask": torch.tensor([1.0, 1.0, 0.0, 0.0])})
    m.update({"loss_mask": torch.tensor([1.0, 1.0, 1.0, 1.0])})
    assert m.compute() == {"data/valid_token_fraction": 0.75}
    m.reset()
    assert m.compute() == {}
