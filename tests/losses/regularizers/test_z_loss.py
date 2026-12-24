"""Unit tests for Helion's ZLoss logit-magnitude regularizer."""

import pytest
import torch
import torch.nn as nn

from helion.core.registry import LOSSES
from helion.losses.regularizers.z_loss import ZLoss


def test_z_loss_registered_in_losses_registry() -> None:
    """Spec §5 (M3 ZLoss): ZLoss is registered in LOSSES under 'z_loss'."""
    assert "z_loss" in LOSSES
    assert LOSSES.get("z_loss") is ZLoss


def test_exact_squared_logsumexp_formula() -> None:
    """Spec §5 (M3 ZLoss): computes coeff * mean(logsumexp(logits, dim=-1)^2)."""
    torch.manual_seed(521)
    reg = ZLoss(coeff=1e-3)
    logits = torch.randn(2, 6, 16)

    res = reg(logits)
    assert set(res.keys()) == {"loss"}
    assert res["loss"].shape == ()

    expected = 1e-3 * torch.logsumexp(logits.float(), dim=-1).pow(2).mean()
    # Matches closed-form float32 logsumexp^2 within 1e-6.
    torch.testing.assert_close(res["loss"].float(), expected, atol=1e-6, rtol=1e-6)


def test_z_loss_gradients_pull_exploding_logits_down_over_steps() -> None:
    """Spec §5 (M3 ZLoss Diagnostic): optimization steps pull exploding logsumexp^2 down."""
    torch.manual_seed(522)
    # Initialize exploding positive-drifted logits (~ +80 mean, ~50 std).
    logits = nn.Parameter(torch.randn(2, 5, 24) * 50.0 + 80.0)
    reg = ZLoss(coeff=1e-2)
    # With N=10 rows, 2*coeff*lr/N = 0.16 < 1 ensures monotone contraction past < 0.5 in 20 steps.
    optimizer = torch.optim.SGD([logits], lr=80.0)

    initial_lse_sq = torch.logsumexp(logits.detach(), dim=-1).pow(2).mean().item()
    prev_val = initial_lse_sq
    for _ in range(20):
        optimizer.zero_grad()
        loss = reg(logits)["loss"]
        assert torch.isfinite(loss)
        loss.backward()
        assert logits.grad is not None and torch.isfinite(logits.grad).all()
        optimizer.step()
        curr_val = torch.logsumexp(logits.detach(), dim=-1).pow(2).mean().item()
        assert curr_val < prev_val
        prev_val = curr_val

    assert prev_val < initial_lse_sq * 0.5


def test_negative_coeff_raises_value_error() -> None:
    """Spec §5 (M3 ZLoss): negative coeff raises ValueError."""
    assert ZLoss(coeff=0.0)(torch.randn(2, 3, 8))["loss"].item() == 0.0
    with pytest.raises(ValueError):
        ZLoss(coeff=-1e-4)


def test_z_loss_masks_ignored_tokens_and_computes_fp32() -> None:
    """ZLoss excludes ignored labels (-100) and loss_mask=0 tokens in float32."""
    reg = ZLoss(coeff=1.0)
    logits = torch.tensor([[[10.0, 8.0, 2.0], [100.0, 100.0, 100.0]]], dtype=torch.bfloat16)
    labels = torch.tensor([[0, -100]], dtype=torch.int64)
    res = reg(logits, labels=labels)
    expected = torch.logsumexp(logits[:, :1, :].float(), dim=-1).pow(2).mean()
    assert res["loss"].dtype == torch.float32
    torch.testing.assert_close(res["loss"], expected, atol=1e-4, rtol=1e-4)

    mask = torch.tensor([[1.0, 0.0]], dtype=torch.float32)
    res_m = reg(logits, loss_mask=mask)
    torch.testing.assert_close(res_m["loss"], expected, atol=1e-4, rtol=1e-4)
