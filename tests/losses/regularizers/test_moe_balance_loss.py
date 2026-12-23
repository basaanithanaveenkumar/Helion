"""Unit tests for Helion's MoeBalanceLoss auxiliary regularizer."""

import pytest
import torch

from helion.core.registry import LOSSES
from helion.losses.regularizers.moe_balance_loss import MoeBalanceLoss


def test_moe_balance_loss_registered_in_losses_registry() -> None:
    """Spec §5 (M3 MoeBalanceLoss): registered in LOSSES under 'moe_balance_loss'."""
    assert "moe_balance_loss" in LOSSES
    assert LOSSES.get("moe_balance_loss") is MoeBalanceLoss


def test_scales_seq_aux_loss_and_preserves_gradients() -> None:
    """Spec §5 (M3 MoeBalanceLoss): returns scalar coeff * seq_aux_loss with gradient flow."""
    reg = MoeBalanceLoss(coeff=0.025)
    raw_aux = torch.tensor(1.6, requires_grad=True)

    res = reg(raw_aux)
    assert set(res.keys()) == {"loss"}
    assert res["loss"].shape == ()
    torch.testing.assert_close(res["loss"], torch.tensor(0.04), atol=1e-7, rtol=1e-6)

    res["loss"].backward()
    assert raw_aux.grad is not None
    torch.testing.assert_close(raw_aux.grad, torch.tensor(0.025), atol=1e-7, rtol=1e-6)


def test_zero_and_negative_coeff_validation() -> None:
    """Spec §5 (M3 MoeBalanceLoss): coeff=0 yields 0.0; negative coeff raises ValueError."""
    zero_reg = MoeBalanceLoss(coeff=0.0)
    assert zero_reg(torch.tensor(3.5))["loss"].item() == 0.0

    with pytest.raises(ValueError):
        MoeBalanceLoss(coeff=-0.01)
