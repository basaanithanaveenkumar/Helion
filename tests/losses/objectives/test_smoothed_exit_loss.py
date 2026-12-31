"""Unit tests for SmoothedExitLoss."""

import pytest
import torch

from helion.core.registry import LOSSES
from helion.losses.objectives.smoothed_exit_loss import SmoothedExitLoss


def test_registered_in_losses() -> None:
    """SmoothedExitLoss is registered under 'smoothed_exit_loss'."""
    assert LOSSES.get("smoothed_exit_loss") is SmoothedExitLoss


def test_port_specs() -> None:
    """Declares expected input_ports and output_ports."""
    in_names = [p.name for p in SmoothedExitLoss.input_ports]
    out_names = [p.name for p in SmoothedExitLoss.output_ports]
    assert in_names == ["step_losses", "exit_probs", "loss_mask"]
    assert out_names == ["loss", "smoothed_exit_entropy", "min_exit_prob"]


def test_exact_uniform_floor_math() -> None:
    """Computes q_tilde = (1 - epsilon) * q_exit + epsilon / K and weights step_losses."""
    eps_smooth = 0.2
    k = 4
    loss_fn = SmoothedExitLoss(epsilon=eps_smooth)
    step_losses = torch.tensor([[[1.0, 2.0, 3.0, 4.0]]])
    exit_probs = torch.tensor([[[0.7, 0.1, 0.1, 0.1]]])

    q_tilde = (1.0 - eps_smooth) * exit_probs + eps_smooth / k
    expected_loss = (q_tilde * step_losses).sum(dim=-1).mean()

    out = loss_fn(step_losses, exit_probs)
    assert torch.allclose(out["loss"], expected_loss, atol=1e-6)
    assert torch.allclose(out["min_exit_prob"], q_tilde.min(), atol=1e-6)


def test_one_hot_exit_probs_respects_floor_and_is_finite() -> None:
    """One-hot exit_probs satisfy min_exit_prob >= epsilon / K with finite forward & backward."""
    eps_smooth = 0.1
    k = 4
    loss_fn = SmoothedExitLoss(epsilon=eps_smooth)
    step_losses = torch.tensor([[[1.0, 2.0, 3.0, 4.0]]], requires_grad=True)
    exit_probs = torch.tensor([[[1.0, 0.0, 0.0, 0.0]]], requires_grad=True)

    out = loss_fn(step_losses, exit_probs)
    for key, val in out.items():
        assert torch.isfinite(val).all(), f"Non-finite {key}: {val}"
    assert out["min_exit_prob"].item() >= (eps_smooth / k) - 1e-7

    out["loss"].backward()
    assert step_losses.grad is not None and torch.isfinite(step_losses.grad).all()
    assert exit_probs.grad is not None and torch.isfinite(exit_probs.grad).all()


def test_loss_mask_weights_only_valid_tokens() -> None:
    """Optional loss_mask excludes masked tokens from the averaged loss."""
    loss_fn = SmoothedExitLoss(epsilon=0.0)
    step_losses = torch.tensor([[[2.0, 2.0], [100.0, 100.0]]])
    exit_probs = torch.tensor([[[0.5, 0.5], [0.5, 0.5]]])
    mask = torch.tensor([[1.0, 0.0]])

    out = loss_fn(step_losses, exit_probs, loss_mask=mask)
    assert torch.allclose(out["loss"], torch.tensor(2.0), atol=1e-6)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"epsilon": -0.01},
        {"epsilon": 1.01},
        {"epsilon": True},
        {"eps": 0.0},
        {"eps": -1e-6},
        {"eps": False},
    ],
)
def test_invalid_init_raises_value_error(kwargs: dict[str, object]) -> None:
    """Invalid epsilon, eps, or bools raise ValueError."""
    with pytest.raises(ValueError):
        SmoothedExitLoss(**kwargs)  # type: ignore[arg-type]
