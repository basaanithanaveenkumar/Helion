"""Unit tests for ``PpoLoss`` GAE recursion, clipped actor-critic loss, and validation."""

import math

import pytest
import torch

from helion.core.registry import LOSSES
from helion.losses.objectives.ppo_loss import PpoLoss
from helion.rl import PpoLoss as RlPpoLoss


def test_ppo_loss_registered_and_exported() -> None:
    """Verify ``PpoLoss`` is registered in ``LOSSES`` and exported from ``helion.rl``."""
    assert LOSSES.get("ppo_loss") is PpoLoss
    assert RlPpoLoss is PpoLoss


def test_compute_gae_hand_worked_exact_match() -> None:
    """Verify reverse-time GAE recursion and mask zeroing against hand-worked values."""
    loss_fn = PpoLoss(gamma=0.9, gae_lambda=0.8)
    rewards = torch.tensor([[1.0, 2.0, 3.0], [0.5, 1.5, 9.0]], dtype=torch.float32)
    values = torch.tensor([[0.5, 1.0, 1.5], [0.2, 0.4, 5.0]], dtype=torch.float32)
    mask = torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 0.0]], dtype=torch.float32)

    advantages, returns = loss_fn.compute_gae(rewards, values, mask)

    expected_adv = torch.tensor(
        [[3.8696, 3.43, 1.5], [1.452, 1.1, 0.0]],
        dtype=torch.float32,
    )
    expected_ret = torch.tensor(
        [[4.3696, 4.43, 3.0], [1.652, 1.5, 0.0]],
        dtype=torch.float32,
    )
    torch.testing.assert_close(advantages, expected_adv, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(returns, expected_ret, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(returns, (advantages + values) * mask, atol=1e-6, rtol=1e-6)


def test_ppo_loss_forward_hand_worked_and_grad_flow() -> None:
    """Verify clipped policy, clipped value, entropy bonus, Schulman k3 KL, and gradients."""
    loss_fn = PpoLoss(
        clip_eps=0.2,
        vf_clip_eps=0.2,
        vf_coeff=0.5,
        entropy_coeff=0.1,
        kl_coeff=0.05,
        adv_eps=1e-8,
    )
    # Token 0 has log_ratio = log(1.5) -> clipped to 1.2; token 1 has ratio = 1.0; token 2 masked.
    old_log_probs = torch.tensor([[-1.0, -1.0, -1.0]], dtype=torch.float32)
    log_probs = torch.tensor(
        [[-1.0 + math.log(1.5), -1.0, -2.0]], dtype=torch.float32, requires_grad=True
    )
    old_values = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float32)
    values = torch.tensor([[1.5, 1.9, 10.0]], dtype=torch.float32, requires_grad=True)
    advantages = torch.tensor([[2.0, 0.0, 50.0]], dtype=torch.float32)
    returns = torch.tensor([[1.8, 2.1, 0.0]], dtype=torch.float32)
    mask = torch.tensor([[1.0, 1.0, 0.0]], dtype=torch.float32)
    ref_log_probs = torch.tensor([[-1.2, -0.8, -0.5]], dtype=torch.float32)
    entropy = torch.tensor([[0.6, 0.4, 9.0]], dtype=torch.float32)

    out = loss_fn(
        log_probs=log_probs,
        old_log_probs=old_log_probs,
        values=values,
        old_values=old_values,
        advantages=advantages,
        returns=returns,
        mask=mask,
        ref_log_probs=ref_log_probs,
        entropy=entropy,
    )

    # Normalized advantages over valid tokens [2.0, 0.0]: mean=1.0, std=sqrt(1.0 + 1e-8).
    std = math.sqrt(1.0 + 1e-8)
    adv0, adv1 = 1.0 / std, -1.0 / std
    # Token 0: min(1.5 * adv0, 1.2 * adv0) = 1.2 * adv0; Token 1: 1.0 * adv1.
    expected_policy = -(1.2 * adv0 + 1.0 * adv1) / 2.0
    # Value loss: token 0 unclipped (1.5-1.8)^2=0.09, clipped (1.2-1.8)^2=0.36 -> max=0.36.
    # Token 1: unclipped (1.9-2.1)^2=0.04, clipped (1.9-2.1)^2=0.04 -> max=0.04.
    expected_value = 0.5 * (0.36 + 0.04) / 2.0
    expected_entropy = (0.6 + 0.4) / 2.0
    # Schulman k3 KL: exp(ref - logp) - (ref - logp) - 1.
    d0 = -1.2 - (-1.0 + math.log(1.5))
    d1 = -0.8 - (-1.0)
    expected_kl = ((math.exp(d0) - d0 - 1.0) + (math.exp(d1) - d1 - 1.0)) / 2.0
    expected_total = (
        expected_policy
        + 0.5 * expected_value
        - 0.1 * expected_entropy
        + 0.05 * expected_kl
    )

    assert out["policy_loss"].item() == pytest.approx(expected_policy, abs=1e-5)
    assert out["value_loss"].item() == pytest.approx(expected_value, abs=1e-5)
    assert out["entropy"].item() == pytest.approx(expected_entropy, abs=1e-5)
    assert out["kl"].item() == pytest.approx(expected_kl, abs=1e-5)
    assert out["loss"].item() == pytest.approx(expected_total, abs=1e-5)
    assert out["clip_fraction"].item() == pytest.approx(0.5, abs=1e-6)
    assert not out["clip_fraction"].requires_grad

    out["loss"].backward()
    assert log_probs.grad is not None
    assert values.grad is not None
    assert torch.isfinite(log_probs.grad).all()
    assert torch.isfinite(values.grad).all()
    assert log_probs.grad[0, 2].item() == 0.0
    assert values.grad[0, 2].item() == 0.0


def test_ppo_loss_invalid_args_and_shape_mismatch_raise() -> None:
    """Verify invalid constructor hyperparameters and shape mismatches raise ``ValueError``."""
    with pytest.raises(ValueError, match="clip_eps"):
        PpoLoss(clip_eps=1.0)
    with pytest.raises(ValueError, match="vf_clip_eps"):
        PpoLoss(vf_clip_eps=0.0)
    with pytest.raises(ValueError, match="vf_coeff"):
        PpoLoss(vf_coeff=-0.1)
    with pytest.raises(ValueError, match="gamma"):
        PpoLoss(gamma=0.0)
    with pytest.raises(ValueError, match="gae_lambda"):
        PpoLoss(gae_lambda=1.5)

    loss_fn = PpoLoss()
    with pytest.raises(ValueError, match="Expected matching 2D"):
        loss_fn.compute_gae(torch.zeros(2, 3), torch.zeros(2, 4), torch.ones(2, 3))

    t23 = torch.zeros(2, 3)
    t24 = torch.zeros(2, 4)
    with pytest.raises(ValueError, match="Shape mismatch"):
        loss_fn(t23, t24, t23, t23, t23, t23, torch.ones(2, 3))
