"""Unit tests for MiniMax-M1 CispoLoss."""

from __future__ import annotations

import math

import pytest
import torch

from helion.rl.algorithms.cispo_loss import CispoLoss
from helion.rl.algorithms.grpo_loss import GrpoLoss


def test_cispo_loss_exact_numerical_match_with_manual_formula() -> None:
    """CispoLoss matches the exact detached-clamped-weight surrogate formula."""
    torch.manual_seed(0)
    clip_eps_low = 0.2
    clip_eps_high = 0.28
    adv_eps = 1e-6

    log_probs = torch.tensor(
        [[-1.0, -0.5, -2.0], [-0.8, -1.2, -0.4]], dtype=torch.float32, requires_grad=True
    )
    old_log_probs = torch.tensor(
        [[-1.1, -0.9, -1.5], [-0.8, -1.0, -0.9]], dtype=torch.float32
    )
    rewards = torch.tensor([1.0, 0.0], dtype=torch.float32)

    loss_fn = CispoLoss(
        clip_eps_low=clip_eps_low,
        clip_eps_high=clip_eps_high,
        kl_coeff=0.0,
        adv_eps=adv_eps,
    )
    out = loss_fn(log_probs=log_probs, old_log_probs=old_log_probs, rewards=rewards)

    # Manual reference
    adv = (rewards - rewards.mean()) / (rewards.std(unbiased=False) + adv_eps)
    adv_2d = adv.unsqueeze(-1)
    ratio = torch.exp(log_probs - old_log_probs)
    min_r = max(0.0, 1.0 - clip_eps_low)
    max_r = 1.0 + clip_eps_high
    detached_weight = torch.clamp(ratio, min=min_r, max=max_r).detach()
    expected_pg_loss = -(detached_weight * adv_2d * log_probs).mean()

    expected_keys = {
        "loss",
        "kl",
        "mean_reward",
        "clipped_token_frac",
        "exploration_grad_alive_frac",
        "mean_ratio",
    }
    assert set(out.keys()) == expected_keys
    assert torch.allclose(out["loss"], expected_pg_loss, atol=1e-6)
    assert out["kl"].item() == pytest.approx(0.0, abs=1e-7)
    assert out["mean_reward"].item() == pytest.approx(0.5, abs=1e-6)
    assert out["mean_ratio"].item() == pytest.approx(ratio.mean().item(), abs=1e-6)


def test_cispo_preserves_nonzero_gradient_above_upper_clip_unlike_grpo() -> None:
    """For ratio > 1 + clip_eps_high with A > 0, CispoLoss has nonzero grad while GrpoLoss has 0."""
    clip_eps_high = 0.28
    # Construct log_probs so ratio = exp(log_p - old_log_p) = 1.6 > 1.28 on every token
    old_log_probs = torch.full((2, 3), -2.0, dtype=torch.float32)
    target_ratio = 1.6
    init_log_probs = old_log_probs + math.log(target_ratio)
    rewards = torch.tensor([1.0, 0.0], dtype=torch.float32)

    lp_cispo = init_log_probs.clone().detach().requires_grad_(True)
    cispo_fn = CispoLoss(clip_eps_low=1.0, clip_eps_high=clip_eps_high, kl_coeff=0.0, adv_eps=1e-6)
    cispo_out = cispo_fn(log_probs=lp_cispo, old_log_probs=old_log_probs, rewards=rewards)
    cispo_out["loss"].backward()

    lp_grpo = init_log_probs.clone().detach().requires_grad_(True)
    grpo_fn = GrpoLoss(clip_eps=clip_eps_high, kl_coeff=0.0, adv_eps=1e-6)
    grpo_out = grpo_fn(log_probs=lp_grpo, old_log_probs=old_log_probs, rewards=rewards)
    grpo_out["loss"].backward()

    assert lp_cispo.grad is not None
    assert lp_grpo.grad is not None

    # Positive-advantage rollout (row 0): GRPO kills grad; CISPO keeps -(1 + eps_high) * A / N
    adv = cispo_fn.compute_advantages(rewards)
    n_tokens = float(init_log_probs.numel())
    expected_row0_grad = -(1.0 + clip_eps_high) * adv[0].item() / n_tokens

    assert torch.allclose(
        lp_cispo.grad[0],
        torch.full_like(lp_cispo.grad[0], expected_row0_grad),
        atol=1e-6,
    )
    assert lp_cispo.grad[0].abs().min().item() > 0.0
    assert torch.allclose(lp_grpo.grad[0], torch.zeros_like(lp_grpo.grad[0]), atol=1e-7)

    # All tokens exceed 1 + clip_eps_high -> exploration_grad_alive_frac == 1.0
    assert cispo_out["exploration_grad_alive_frac"].item() == pytest.approx(1.0, abs=1e-6)


def test_cispo_lower_bound_disabling_never_produces_negative_weight() -> None:
    """With clip_eps_low >= 1.0, min_r clamps to 0.0 (never negative)."""
    old_log_probs = torch.zeros((2, 2), dtype=torch.float32)
    log_probs = torch.full((2, 2), -5.0, dtype=torch.float32, requires_grad=True)
    rewards = torch.tensor([1.0, 0.0], dtype=torch.float32)

    for clip_eps_low in (1.0, 1.5):
        loss_fn = CispoLoss(clip_eps_low=clip_eps_low, clip_eps_high=0.28, kl_coeff=0.0)
        out = loss_fn(log_probs=log_probs, old_log_probs=old_log_probs, rewards=rewards)
        ratio = torch.exp(log_probs - old_log_probs)
        adv = loss_fn.compute_advantages(rewards).unsqueeze(-1)
        expected = -(torch.clamp(ratio, min=0.0, max=1.28).detach() * adv * log_probs).mean()
        assert torch.allclose(out["loss"], expected, atol=1e-6)
        assert out["exploration_grad_alive_frac"].item() == pytest.approx(0.0, abs=1e-6)


def test_cispo_optional_schulman_k3_kl_penalty() -> None:
    """KL penalty applies Schulman k3 when ref_log_probs is given and kl_coeff > 0."""
    log_probs = torch.tensor([[-1.0, -0.5], [-0.8, -1.2]], dtype=torch.float32)
    old_log_probs = log_probs.clone()
    ref_log_probs = torch.tensor([[-1.2, -0.7], [-0.6, -1.5]], dtype=torch.float32)
    rewards = torch.tensor([1.0, 0.0], dtype=torch.float32)

    loss_no_ref = CispoLoss(kl_coeff=0.05)(log_probs, old_log_probs, rewards, ref_log_probs=None)
    assert loss_no_ref["kl"].item() == pytest.approx(0.0, abs=1e-7)

    loss_zero_coeff = CispoLoss(kl_coeff=0.0)(
        log_probs, old_log_probs, rewards, ref_log_probs=ref_log_probs
    )
    assert loss_zero_coeff["kl"].item() == pytest.approx(0.0, abs=1e-7)

    kl_coeff = 0.05
    loss_with_kl = CispoLoss(kl_coeff=kl_coeff)(
        log_probs, old_log_probs, rewards, ref_log_probs=ref_log_probs
    )
    log_ratio_ref = ref_log_probs - log_probs
    expected_kl = (torch.exp(log_ratio_ref) - log_ratio_ref - 1.0).mean()
    assert torch.allclose(loss_with_kl["kl"], expected_kl, atol=1e-6)
    assert torch.allclose(
        loss_with_kl["loss"],
        loss_zero_coeff["loss"] + kl_coeff * expected_kl,
        atol=1e-6,
    )


def test_cispo_token_mask_and_all_zero_mask_safety() -> None:
    """Masked tokens are excluded from loss/telemetry, and all-zero mask is finite."""
    log_probs = torch.tensor([[-1.0, -0.5, -10.0], [-0.8, -1.2, -10.0]], dtype=torch.float32)
    old_log_probs = torch.tensor([[-1.0, -0.5, -1.0], [-0.8, -1.2, -1.0]], dtype=torch.float32)
    rewards = torch.tensor([1.0, 0.0], dtype=torch.float32)
    mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]], dtype=torch.float32)

    loss_fn = CispoLoss(clip_eps_low=1.0, clip_eps_high=0.28, kl_coeff=0.0)
    out_masked = loss_fn(log_probs, old_log_probs, rewards, token_mask=mask)
    out_sliced = loss_fn(log_probs[:, :2], old_log_probs[:, :2], rewards)
    assert torch.allclose(out_masked["loss"], out_sliced["loss"], atol=1e-6)
    assert torch.allclose(out_masked["mean_ratio"], out_sliced["mean_ratio"], atol=1e-6)

    zero_mask = torch.zeros_like(log_probs)
    out_zero = loss_fn(log_probs, old_log_probs, rewards, token_mask=zero_mask)
    for key, val in out_zero.items():
        assert torch.isfinite(val), f"Expected finite tensor for {key}, got {val}"


def test_cispo_invalid_shapes_raise_value_error() -> None:
    """Mismatched log_probs/old_log_probs or non-1D rewards raise ValueError."""
    loss_fn = CispoLoss()
    log_probs = torch.zeros((2, 3), dtype=torch.float32)
    old_log_probs = torch.zeros((2, 4), dtype=torch.float32)
    rewards = torch.tensor([1.0, 0.0], dtype=torch.float32)

    with pytest.raises(ValueError):
        loss_fn(log_probs=log_probs, old_log_probs=old_log_probs, rewards=rewards)

    with pytest.raises(ValueError):
        loss_fn(
            log_probs=log_probs,
            old_log_probs=log_probs,
            rewards=rewards.unsqueeze(-1),
        )
