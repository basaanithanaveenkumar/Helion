"""Unit tests for AgenticLoss observation-masked asymmetric clipped surrogate."""

import pytest
import torch

from helion.rl.algorithms.agentic_loss import AgenticLoss


def test_exact_zero_gradient_on_masked_observation_tokens() -> None:
    """Requirement: Masked tokens get exact 0.0 grad; active tokens get non-zero grad."""
    loss_fn = AgenticLoss(clip_eps_low=0.2, clip_eps_high=0.28, kl_coeff=0.0)
    log_probs = torch.tensor(
        [[-1.0, -1.2, -0.8, -1.1], [-0.9, -1.3, -0.7, -1.0]],
        dtype=torch.float32,
        requires_grad=True,
    )
    old_log_probs = log_probs.detach().clone()
    rewards = torch.tensor([1.0, 0.0], dtype=torch.float32)
    # Columns 1 and 2 are masked observation tokens.
    loss_mask = torch.tensor(
        [[1.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]],
        dtype=torch.float32,
    )

    out = loss_fn(log_probs, old_log_probs, rewards, loss_mask)
    out["loss"].backward()

    assert log_probs.grad is not None
    assert torch.all(log_probs.grad[:, 1:3] == 0.0)
    assert torch.all(log_probs.grad[:, 0] != 0.0)
    assert torch.all(log_probs.grad[:, 3] != 0.0)


def test_asymmetric_clipping_bounds() -> None:
    """Requirement: Asymmetric clipping clamps below 0.8 and above 1.28."""
    loss_fn = AgenticLoss(clip_eps_low=0.2, clip_eps_high=0.28, kl_coeff=0.0)
    old_log_probs = torch.zeros((2, 2), dtype=torch.float32)
    rewards = torch.tensor([1.0, 0.0], dtype=torch.float32)
    loss_mask = torch.ones((2, 2), dtype=torch.float32)

    # Row 0 (+adv): ratio > 1.28 is clipped so grad wrt log_probs[0] is 0.
    # Row 1 (-adv): ratio < 0.8 is clipped so grad wrt log_probs[1] is 0.
    log_probs = torch.tensor(
        [[0.5, 0.5], [-0.5, -0.5]],  # exp(0.5) ~= 1.648 > 1.28; exp(-0.5) ~= 0.606 < 0.8
        dtype=torch.float32,
        requires_grad=True,
    )
    out = loss_fn(log_probs, old_log_probs, rewards, loss_mask)
    out["loss"].backward()

    assert log_probs.grad is not None
    assert torch.allclose(log_probs.grad, torch.zeros_like(log_probs.grad), atol=1e-7)


def test_uniform_rewards_produce_zero_advantage_and_zero_policy_loss() -> None:
    """Requirement: Uniform rewards yield zero group-relative advantages and zero policy loss."""
    loss_fn = AgenticLoss(clip_eps_low=0.2, clip_eps_high=0.28, kl_coeff=0.0)
    rewards = torch.tensor([1.0, 1.0, 1.0, 1.0], dtype=torch.float32)
    adv = loss_fn.compute_advantages(rewards)
    assert torch.allclose(adv, torch.zeros_like(adv), atol=1e-7)

    log_probs = torch.full((4, 3), -1.0, dtype=torch.float32)
    old_log_probs = torch.full((4, 3), -1.1, dtype=torch.float32)
    loss_mask = torch.ones((4, 3), dtype=torch.float32)
    out = loss_fn(log_probs, old_log_probs, rewards, loss_mask)
    assert out["loss"].item() == pytest.approx(0.0, abs=1e-7)


def test_schulman_k3_kl_penalty_behavior_and_masking() -> None:
    """Requirement: KL is 0 when ref==log_probs, >0 when unmasked tokens differ."""
    loss_fn = AgenticLoss(clip_eps_low=0.2, clip_eps_high=0.28, kl_coeff=0.1)
    log_probs = torch.tensor([[-1.0, -1.0], [-1.0, -1.0]], dtype=torch.float32)
    old_log_probs = log_probs.clone()
    rewards = torch.tensor([1.0, 1.0], dtype=torch.float32)
    loss_mask = torch.tensor([[1.0, 0.0], [1.0, 0.0]], dtype=torch.float32)

    out_same = loss_fn(
        log_probs, old_log_probs, rewards, loss_mask, ref_log_probs=log_probs.clone()
    )
    assert out_same["kl"].item() == pytest.approx(0.0, abs=1e-7)

    # Difference only on masked column 1 should still produce 0 KL.
    ref_diff_masked = torch.tensor([[-1.0, -2.0], [-1.0, -2.0]], dtype=torch.float32)
    out_masked = loss_fn(
        log_probs, old_log_probs, rewards, loss_mask, ref_log_probs=ref_diff_masked
    )
    assert out_masked["kl"].item() == pytest.approx(0.0, abs=1e-7)

    # Difference on active column 0 must produce strictly positive KL.
    ref_diff_active = torch.tensor([[-1.5, -1.0], [-1.5, -1.0]], dtype=torch.float32)
    out_active = loss_fn(
        log_probs, old_log_probs, rewards, loss_mask, ref_log_probs=ref_diff_active
    )
    assert out_active["kl"].item() > 0.0


def test_shape_mismatch_raises_value_error() -> None:
    """Requirement: Mismatched tensor shapes raise ValueError."""
    loss_fn = AgenticLoss()
    log_probs = torch.zeros((2, 4), dtype=torch.float32)
    old_log_probs = torch.zeros((2, 3), dtype=torch.float32)
    rewards = torch.tensor([1.0, 0.0], dtype=torch.float32)
    loss_mask = torch.ones((2, 4), dtype=torch.float32)

    with pytest.raises(ValueError):
        loss_fn(log_probs, old_log_probs, rewards, loss_mask)
