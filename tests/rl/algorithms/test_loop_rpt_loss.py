"""Unit tests for LoopRptLoss."""

import pytest
import torch

from helion.rl.algorithms.loop_rpt_loss import LoopRptLoss


def test_compute_advantages_unbiased_zero_sum_detached() -> None:
    """Advantages equal G/(G-1) * (r - mean(r)), sum to 0, and are detached."""
    loss_fn = LoopRptLoss()
    rewards = torch.tensor(
        [[[1.0, 2.0]], [[3.0, 4.0]], [[5.0, 6.0]], [[7.0, 8.0]]],
        requires_grad=True,
    )  # (G=4, B=1, T=2)

    adv = loss_fn.compute_advantages(rewards)
    expected = (4.0 / 3.0) * (rewards.detach() - rewards.detach().mean(dim=0, keepdim=True))
    assert torch.allclose(adv, expected, atol=1e-6)
    assert torch.allclose(adv.sum(dim=0), torch.zeros(1, 2), atol=1e-6)
    assert adv.requires_grad is False


def test_rejects_group_size_less_than_two() -> None:
    """Group size G < 2 raises ValueError."""
    loss_fn = LoopRptLoss()
    rewards = torch.zeros(1, 2, 3)
    with pytest.raises(ValueError):
        loss_fn.compute_advantages(rewards)


def test_asymmetric_clipping_bounds() -> None:
    """clip_eps_low != clip_eps_high clips negative and positive ratios asymmetrically."""
    loss_fn = LoopRptLoss(clip_eps_low=0.1, clip_eps_high=0.5, exit_entropy_coeff=0.0)
    old_lp = torch.zeros(2, 1, 1)
    # Ratio = exp(0.35) ~= 1.419: clipped under symmetric 0.1, NOT clipped under high=0.5
    lp = torch.tensor([[[0.35]], [[0.0]]])
    rewards = torch.tensor([[[2.0]], [[0.0]]])

    out = loss_fn(lp, old_lp, rewards)
    assert torch.isfinite(out["loss"]).all()
    assert out["clip_fraction"].item() == pytest.approx(0.0, abs=1e-6)

    # Ratio = exp(-0.35) ~= 0.705 < 1 - 0.1 = 0.9 with negative advantage -> clipped
    lp_neg = torch.tensor([[[-0.35]], [[0.0]]])
    rewards_neg = torch.tensor([[[-2.0]], [[0.0]]])
    out_neg = loss_fn(lp_neg, old_lp, rewards_neg)
    assert out_neg["clip_fraction"].item() > 0.0


def test_exit_entropy_bonus_and_one_hot_safety() -> None:
    """Subtracts exit_entropy_coeff * H(exit_probs) with finite forward/backward on one-hot."""
    coeff = 0.05
    loss_fn = LoopRptLoss(exit_entropy_coeff=coeff)
    lp = torch.zeros(2, 1, 2, requires_grad=True)
    old_lp = torch.zeros(2, 1, 2)
    rewards = torch.tensor([[[1.0, 2.0]], [[0.0, 0.0]]])

    # Uniform exit_probs -> positive entropy
    uniform_exit = torch.full((2, 1, 2, 4), 0.25)
    out_u = loss_fn(lp, old_lp, rewards, exit_probs=uniform_exit)
    assert torch.allclose(
        out_u["loss"], out_u["policy_loss"] - coeff * out_u["exit_entropy"], atol=1e-6
    )

    # Exact one-hot exit_probs -> no NaN/Inf in forward or backward
    one_hot = torch.tensor([[[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]]]).expand(2, 1, 2, 4)
    one_hot = one_hot.clone().requires_grad_(True)
    out_oh = loss_fn(lp, old_lp, rewards, exit_probs=one_hot)
    for key, val in out_oh.items():
        assert torch.isfinite(val).all(), f"Non-finite {key}: {val}"
    out_oh["loss"].backward()
    assert lp.grad is not None and torch.isfinite(lp.grad).all()
    assert one_hot.grad is not None and torch.isfinite(one_hot.grad).all()


def test_token_mask_averages_only_valid_tokens() -> None:
    """Optional token_mask excludes masked tokens from the loss average."""
    loss_fn = LoopRptLoss(exit_entropy_coeff=0.0)
    old_lp = torch.zeros(2, 1, 2)
    lp = torch.tensor([[[0.0, 0.5]], [[0.0, -0.5]]])
    rewards = torch.tensor([[[1.0, 100.0]], [[0.0, -100.0]]])
    mask = torch.tensor([[1.0, 0.0]])

    out_masked = loss_fn(lp, old_lp, rewards, token_mask=mask)
    out_first = loss_fn(lp[:, :, :1], old_lp[:, :, :1], rewards[:, :, :1])
    assert torch.allclose(out_masked["loss"], out_first["loss"], atol=1e-6)
