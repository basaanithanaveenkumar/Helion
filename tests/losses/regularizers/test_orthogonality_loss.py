"""Unit tests for OrthogonalityLoss."""

import pytest
import torch

from helion.core.registry import LOSSES
from helion.losses.regularizers.orthogonality_loss import OrthogonalityLoss


def test_orthogonality_loss_registered() -> None:
    """OrthogonalityLoss is registered in LOSSES as 'orthogonality_loss'."""
    assert LOSSES.get("orthogonality_loss") is OrthogonalityLoss


def test_orthogonality_loss_zero_coeff_returns_scalar_float32_zero() -> None:
    """coeff=0.0 short-circuits to a scalar float32 zero tensor."""
    loss_fn = OrthogonalityLoss(coeff=0.0)
    weight = torch.randn(4, 6, dtype=torch.bfloat16)

    out = loss_fn(weight)
    loss = out["loss"]
    assert loss.shape == ()
    assert loss.dtype == torch.float32
    assert loss.item() == 0.0


@pytest.mark.parametrize("shape", [(8, 4), (4, 8), (6, 6)])
def test_orthogonality_loss_orthonormal_matrix_near_zero(shape: tuple[int, int]) -> None:
    """Orthonormal tall, wide, and square matrices yield ~0.0 loss."""
    torch.manual_seed(0)
    weight = torch.empty(shape)
    torch.nn.init.orthogonal_(weight)

    loss_fn = OrthogonalityLoss(coeff=1.0)
    loss = loss_fn(weight)["loss"]
    assert loss.shape == ()
    assert loss.dtype == torch.float32
    assert loss.item() == pytest.approx(0.0, abs=1e-6)


def test_orthogonality_loss_positive_proportional_and_finite_grad() -> None:
    """Non-orthogonal weight gives positive loss proportional to coeff with finite grads."""
    torch.manual_seed(42)
    base = torch.randn(5, 3)

    w1 = base.clone().requires_grad_(True)
    w2 = base.clone().requires_grad_(True)

    loss_1 = OrthogonalityLoss(coeff=0.1)(w1)["loss"]
    loss_2 = OrthogonalityLoss(coeff=0.25)(w2)["loss"]

    assert loss_1.item() > 0.0
    assert loss_2.item() == pytest.approx(2.5 * loss_1.item(), rel=1e-6)

    loss_2.backward()
    assert w2.grad is not None
    assert w2.grad.shape == w2.shape
    assert torch.isfinite(w2.grad).all()


def test_orthogonality_loss_rejects_negative_coeff() -> None:
    """Negative coeff raises ValueError."""
    with pytest.raises(ValueError, match="coeff"):
        OrthogonalityLoss(coeff=-1e-3)


@pytest.mark.parametrize("shape", [(4,), (2, 3, 4)])
def test_orthogonality_loss_rejects_non_2d_tensors(shape: tuple[int, ...]) -> None:
    """Non-2D weight tensors raise ValueError when coeff > 0."""
    loss_fn = OrthogonalityLoss(coeff=0.1)
    with pytest.raises(ValueError, match="2D"):
        loss_fn(torch.randn(shape))
