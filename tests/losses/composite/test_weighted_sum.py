"""Unit tests for Helion's WeightedSum composite loss combinator."""

import pytest
import torch

from helion.core.registry import LOSSES
from helion.losses.composite.weighted_sum import WeightedSum


def test_weighted_sum_registered_in_losses_registry() -> None:
    """Spec §5 (M3 WeightedSum): WeightedSum is registered in LOSSES under 'weighted_sum'."""
    assert "weighted_sum" in LOSSES
    assert LOSSES.get("weighted_sum") is WeightedSum


def test_linear_combination_and_exact_partial_derivatives() -> None:
    """Spec §5 (M3 WeightedSum): computes sum(w_i * L_i) with exact gradient weights."""
    combinator = WeightedSum(weights={"ce": 1.0, "mtp": 0.3, "z": 0.01})
    ce = torch.tensor(2.5, requires_grad=True)
    mtp = torch.tensor(3.0, requires_grad=True)
    z_term = torch.tensor(10.0, requires_grad=True)

    res = combinator({"ce": ce, "mtp": mtp, "z": z_term})
    assert set(res.keys()) == {"loss"}
    assert res["loss"].shape == ()
    # 1.0 * 2.5 + 0.3 * 3.0 + 0.01 * 10.0 = 3.5.
    torch.testing.assert_close(res["loss"], torch.tensor(3.5), atol=1e-6, rtol=1e-6)

    res["loss"].backward()
    assert ce.grad is not None and mtp.grad is not None and z_term.grad is not None
    torch.testing.assert_close(ce.grad, torch.tensor(1.0), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(mtp.grad, torch.tensor(0.3), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(z_term.grad, torch.tensor(0.01), atol=1e-6, rtol=1e-6)


def test_empty_weights_or_missing_loss_key_raises_error() -> None:
    """Spec §5 (M3 WeightedSum): empty weights or missing input key raises error."""
    with pytest.raises(ValueError):
        WeightedSum(weights={})

    combinator = WeightedSum(weights={"ce": 1.0, "aux": 0.1})
    with pytest.raises((KeyError, ValueError)):
        combinator({"ce": torch.tensor(1.0)})
