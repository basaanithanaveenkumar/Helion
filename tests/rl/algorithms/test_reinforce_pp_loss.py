"""Unit tests for ReinforcePpLoss returns, whitening, clipping, and gradients."""

import pytest
import torch

from helion.rl.algorithms.reinforce_pp_loss import ReinforcePpLoss


def test_reward_clamping_enabled_and_disabled() -> None:
    """Outcome rewards are clamped to [-reward_clip, reward_clip] unless reward_clip == 0.0."""
    log_probs = torch.zeros(2, 3)
    rewards = torch.tensor([25.0, -30.0])

    clamped_loss = ReinforcePpLoss(kl_coeff=0.0, reward_clip=10.0)
    returns_clamped = clamped_loss.compute_returns(log_probs=log_probs, rewards=rewards)
    expected_clamped = torch.tensor([[10.0, 10.0, 10.0], [-10.0, -10.0, -10.0]])
    assert torch.allclose(returns_clamped, expected_clamped)

    unclamped_loss = ReinforcePpLoss(kl_coeff=0.0, reward_clip=0.0)
    returns_unclamped = unclamped_loss.compute_returns(log_probs=log_probs, rewards=rewards)
    expected_unclamped = torch.tensor([[25.0, 25.0, 25.0], [-30.0, -30.0, -30.0]])
    assert torch.allclose(returns_unclamped, expected_unclamped)


def test_outcome_reward_placed_at_last_valid_token_with_padding() -> None:
    """Outcome reward sits at each sequence's last valid token and padded positions are zero."""
    log_probs = torch.zeros(2, 4)
    rewards = torch.tensor([3.0, -2.0])
    token_mask = torch.tensor(
        [
            [1.0, 1.0, 0.0, 0.0],  # last valid index = 1
            [1.0, 1.0, 1.0, 0.0],  # last valid index = 2
        ]
    )

    loss_fn = ReinforcePpLoss(kl_coeff=0.0, reward_clip=0.0)
    returns = loss_fn.compute_returns(log_probs=log_probs, rewards=rewards, token_mask=token_mask)

    expected = torch.tensor(
        [
            [3.0, 3.0, 0.0, 0.0],
            [-2.0, -2.0, -2.0, 0.0],
        ]
    )
    assert torch.allclose(returns, expected)


def test_reverse_cumulative_return_with_per_token_kl_shaping() -> None:
    """G_t equals reverse cumsum of per-token KL shaping plus terminal outcome reward."""
    log_probs = torch.tensor([[0.5, -0.5, 1.0]])
    ref_log_probs = torch.tensor([[0.0, 0.5, 0.0]])
    # log_probs - ref_log_probs = [0.5, -1.0, 1.0]
    # -kl_coeff * (log_probs - ref_log_probs) with kl_coeff=0.2 => [-0.1, 0.2, -0.2]
    # Terminal outcome reward 2.0 at t=2 => r = [-0.1, 0.2, 1.8]
    # Reverse cumsum (gamma=1.0): G_2 = 1.8, G_1 = 2.0, G_0 = 1.9
    rewards = torch.tensor([2.0])

    loss_fn = ReinforcePpLoss(kl_coeff=0.2, reward_clip=0.0)
    returns = loss_fn.compute_returns(
        log_probs=log_probs,
        rewards=rewards,
        ref_log_probs=ref_log_probs,
    )
    expected = torch.tensor([[1.9, 2.0, 1.8]])
    assert torch.allclose(returns, expected, atol=1e-6)


def test_global_advantage_whitening_and_detached() -> None:
    """Global whitening normalizes across all valid tokens to mean ~ 0, std ~ 1, detached."""
    returns = torch.tensor(
        [
            [1.0, 2.0, 100.0],
            [3.0, 4.0, 5.0],
        ],
        requires_grad=True,
    )
    token_mask = torch.tensor(
        [
            [1.0, 1.0, 0.0],
            [1.0, 1.0, 1.0],
        ]
    )

    loss_fn = ReinforcePpLoss(global_adv_norm=True, adv_eps=1e-6)
    adv = loss_fn.normalize_advantages(returns=returns, token_mask=token_mask)

    assert not adv.requires_grad
    valid_adv = adv[token_mask.bool()]
    assert torch.isclose(valid_adv.mean(), torch.tensor(0.0), atol=1e-5)
    assert torch.isclose(valid_adv.std(unbiased=False), torch.tensor(1.0), atol=1e-4)


def test_global_adv_norm_false_preserves_raw_detached_returns() -> None:
    """global_adv_norm=False skips whitening and returns detached raw returns."""
    returns = torch.tensor([[1.5, -0.5], [2.5, 0.0]], requires_grad=True)
    loss_fn = ReinforcePpLoss(global_adv_norm=False)
    adv = loss_fn.normalize_advantages(returns=returns)

    assert not adv.requires_grad
    assert torch.allclose(adv, returns.detach())


def test_ppo_clipping_activates_and_reports_clip_frac() -> None:
    """PPO ratio clipping activates and reports clip_frac > 0 when ratio exceeds [1-eps, 1+eps]."""
    old_log_probs = torch.zeros(2, 4)
    # exp(0.8) ~= 2.225 > 1.2, exp(-0.8) ~= 0.449 < 0.8 -> clipped
    log_probs = torch.tensor(
        [
            [0.8, 0.0, -0.8, 0.0],
            [0.0, 0.8, 0.0, -0.8],
        ],
        requires_grad=True,
    )
    rewards = torch.tensor([1.0, -1.0])

    loss_fn = ReinforcePpLoss(clip_eps=0.2, kl_coeff=0.0)
    out = loss_fn(log_probs=log_probs, old_log_probs=old_log_probs, rewards=rewards)
    assert out["clip_frac"].item() > 0.0


def test_forward_output_keys_finite_and_backward_grads() -> None:
    """Forward returns exact diagnostic keys, finite loss, and gradients flow to log_probs."""
    torch.manual_seed(0)
    log_probs = torch.randn(3, 5, requires_grad=True)
    old_log_probs = log_probs.detach().clone()
    ref_log_probs = torch.randn(3, 5)
    rewards = torch.tensor([1.0, 0.0, -1.0])
    token_mask = torch.tensor(
        [
            [1.0, 1.0, 1.0, 1.0, 0.0],
            [1.0, 1.0, 1.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0, 1.0],
        ]
    )

    loss_fn = ReinforcePpLoss(clip_eps=0.2, kl_coeff=0.05)
    out = loss_fn(
        log_probs=log_probs,
        old_log_probs=old_log_probs,
        rewards=rewards,
        ref_log_probs=ref_log_probs,
        token_mask=token_mask,
    )

    assert set(out.keys()) == {"loss", "kl", "mean_reward", "adv_std", "clip_frac"}
    assert torch.isfinite(out["loss"])

    out["loss"].backward()
    assert log_probs.grad is not None
    assert torch.isfinite(log_probs.grad).all()
    assert log_probs.grad.abs().sum().item() > 0.0


def test_shape_mismatch_raises_value_error() -> None:
    """Mismatched tensor shapes or dimensions raise ValueError."""
    loss_fn = ReinforcePpLoss()

    with pytest.raises(ValueError):
        loss_fn(
            log_probs=torch.zeros(2, 4),
            old_log_probs=torch.zeros(2, 3),
            rewards=torch.zeros(2),
        )

    with pytest.raises(ValueError):
        loss_fn(
            log_probs=torch.zeros(2, 4),
            old_log_probs=torch.zeros(2, 4),
            rewards=torch.zeros(3),
        )

    with pytest.raises(ValueError):
        loss_fn(
            log_probs=torch.zeros(2, 3, 4),
            old_log_probs=torch.zeros(2, 3, 4),
            rewards=torch.zeros(2),
        )
