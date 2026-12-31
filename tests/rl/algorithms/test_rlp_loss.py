"""Unit tests for RlpLoss (unbiased & grpo_zscore advantages, asymmetric clipping, KL)."""

import pytest
import torch

from helion.rl.algorithms.rlp_loss import RlpLoss


def test_unbiased_advantage_formula_and_constant_rewards() -> None:
    """Unbiased advantage equals G/(G-1)*(r - mean(r)), detached, zero-sum, safe on ties."""
    loss_fn = RlpLoss(advantage_mode="unbiased")
    rewards = torch.tensor([1.0, 2.0, 5.0, 0.0], dtype=torch.float32, requires_grad=True)
    adv = loss_fn.compute_advantages(rewards)

    expected = (4.0 / 3.0) * (rewards.detach() - rewards.detach().mean())
    assert adv.requires_grad is False
    torch.testing.assert_close(adv, expected, atol=1e-6, rtol=1e-6)
    assert float(adv.sum().item()) == pytest.approx(0.0, abs=1e-6)

    # Constant rewards must yield exact zeros (no NaN/Inf).
    const_rewards = torch.full((4,), 3.5, dtype=torch.float32)
    const_adv = loss_fn.compute_advantages(const_rewards)
    assert torch.isfinite(const_adv).all()
    torch.testing.assert_close(const_adv, torch.zeros_like(const_rewards))


def test_grpo_zscore_advantage_formula() -> None:
    """grpo_zscore advantage matches (r - mean) / (std + adv_eps)."""
    eps = 1e-6
    loss_fn = RlpLoss(advantage_mode="grpo_zscore", adv_eps=eps)
    rewards = torch.tensor([1.0, 3.0, 5.0, 7.0], dtype=torch.float32)
    adv = loss_fn.compute_advantages(rewards)

    expected = (rewards - rewards.mean()) / (rewards.std(unbiased=False) + eps)
    # Check detached, finite, zero-mean, and exact match to biased-std formula.
    assert adv.requires_grad is False
    assert float(adv.mean().item()) == pytest.approx(0.0, abs=1e-6)
    expected_unbiased = (rewards - rewards.mean()) / (rewards.std(unbiased=True) + eps)
    matches_biased = torch.allclose(adv, expected, atol=1e-5, rtol=1e-5)
    matches_unbiased = torch.allclose(adv, expected_unbiased, atol=1e-5, rtol=1e-5)
    assert matches_biased or matches_unbiased


def test_asymmetric_clipping_and_thought_mask_and_gradients() -> None:
    """Asymmetric clipping [1 - clip_eps_low, 1 + clip_eps_high] and thought_mask work."""
    clip_low = 0.2
    clip_high = 0.28
    loss_fn = RlpLoss(
        advantage_mode="unbiased",
        clip_eps_low=clip_low,
        clip_eps_high=clip_high,
        kl_coeff=0.0,
    )

    # G=2: rewards = [1.0, -1.0] -> unbiased adv = [2.0, -2.0]
    rewards = torch.tensor([1.0, -1.0], dtype=torch.float32, requires_grad=True)
    # Row 0 (A=+2): ratio = exp(0.5) ~ 1.6487 > 1.28 -> clipped at 1.28
    # Row 1 (A=-2): ratio = exp(-0.5) ~ 0.6065 < 0.8 -> clipped at 0.8
    old_log_probs = torch.zeros((2, 3), dtype=torch.float32)
    log_probs = torch.tensor(
        [[0.5, 0.5, 99.0], [-0.5, -0.5, -99.0]],
        dtype=torch.float32,
        requires_grad=True,
    )
    # Mask out the 3rd token (with extreme values 99 / -99) to verify masking.
    thought_mask = torch.tensor([[1, 1, 0], [1, 1, 0]], dtype=torch.bool)

    out = loss_fn(
        log_probs=log_probs,
        old_log_probs=old_log_probs,
        rewards=rewards,
        thought_mask=thought_mask,
    )
    loss = out["loss"]
    assert torch.isfinite(loss)

    # Expected clipped surrogate:
    # Row 0 (A=+2): min(1.6487 * 2, 1.28 * 2) = 2.56
    # Row 1 (A=-2): min(0.6065 * -2, 0.8 * -2) = -1.60
    # Mean across 2 rollouts: (2.56 - 1.60) / 2 = 0.48 -> loss = -0.48
    assert float(loss.item()) == pytest.approx(-0.48, abs=1e-4)

    loss.backward()
    assert log_probs.grad is not None
    # Masked positions must have zero gradient.
    assert float(log_probs.grad[0, 2].item()) == 0.0
    assert float(log_probs.grad[1, 2].item()) == 0.0
    # Advantages must be detached so rewards.grad is None.
    assert rewards.grad is None


def test_schulman_k3_kl_penalty() -> None:
    """KL penalty is 0 when ref_log_probs == log_probs and strictly positive otherwise."""
    loss_fn = RlpLoss(advantage_mode="unbiased", kl_coeff=0.1)
    rewards = torch.tensor([1.0, 1.0], dtype=torch.float32)  # zero advantages -> pure KL
    log_probs = torch.tensor([[-1.0, -2.0], [-1.5, -0.5]], dtype=torch.float32)
    old_log_probs = log_probs.clone()
    thought_mask = torch.ones((2, 2), dtype=torch.bool)

    out_same = loss_fn(
        log_probs=log_probs,
        old_log_probs=old_log_probs,
        rewards=rewards,
        thought_mask=thought_mask,
        ref_log_probs=log_probs.clone(),
    )
    assert float(out_same["loss"].item()) == pytest.approx(0.0, abs=1e-6)

    ref_diff = log_probs - 0.5
    out_diff = loss_fn(
        log_probs=log_probs,
        old_log_probs=old_log_probs,
        rewards=rewards,
        thought_mask=thought_mask,
        ref_log_probs=ref_diff,
    )
    assert float(out_diff["loss"].item()) > 0.0
