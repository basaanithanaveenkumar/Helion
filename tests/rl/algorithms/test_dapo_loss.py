"""Unit tests for DapoLoss (Clip-Higher, token-level averaging, KL)."""

import math

import pytest
import torch

from helion.rl.algorithms.dapo_loss import DapoLoss


def test_compute_advantages_1d_and_2d() -> None:
    """Advantages are zero-mean and normalized within the last dimension."""
    loss_fn = DapoLoss(adv_eps=1e-6)
    r_1d = torch.tensor([0.0, 1.0, 2.0, 3.0])
    adv_1d = loss_fn.compute_advantages(r_1d)
    assert adv_1d.shape == (4,)
    assert adv_1d.mean().item() == pytest.approx(0.0, abs=1e-6)

    r_2d = torch.tensor([[0.0, 2.0, 4.0], [1.0, 1.0, 3.0]])
    adv_2d = loss_fn.compute_advantages(r_2d)
    assert adv_2d.shape == (2, 3)
    assert torch.allclose(adv_2d.mean(dim=-1), torch.zeros(2), atol=1e-6)


def test_asymmetric_clip_higher() -> None:
    """Ratio 1.25 is unclipped at eps_high=0.28 and clipped at eps_high=0.20."""
    # Positive advantage on rollout 1, negative on rollout 0
    rewards = torch.tensor([0.0, 1.0])
    old_lp = torch.zeros(2, 4)
    # Only rollout 1 has ratio = 1.25; rollout 0 has ratio = 1.0
    log_probs = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.0],
            [math.log(1.25)] * 4,
        ]
    )

    loss_high = DapoLoss(clip_eps_low=0.20, clip_eps_high=0.28)
    out_high = loss_high(log_probs, old_lp, rewards)
    assert out_high["clip_high_frac"].item() == pytest.approx(0.0)

    loss_sym = DapoLoss(clip_eps_low=0.20, clip_eps_high=0.20)
    out_sym = loss_sym(log_probs, old_lp, rewards)
    assert out_sym["clip_high_frac"].item() > 0.0


def test_token_level_vs_sequence_averaged_unequal_masks() -> None:
    """Token-level and sequence-averaged losses differ on unequal-length masks."""
    torch.manual_seed(42)
    rewards = torch.tensor([[1.0, 0.0]])
    old_lp = torch.zeros(1, 2, 6)
    # Rollout 0 has 1 valid token; rollout 1 has 6 valid tokens
    log_probs = torch.tensor(
        [[[0.15, 0.0, 0.0, 0.0, 0.0, 0.0], [0.05, 0.05, 0.05, 0.05, 0.05, 0.05]]]
    )
    mask = torch.tensor([[[1, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1]]], dtype=torch.bool)

    out_tok = DapoLoss(token_level_loss=True)(
        log_probs, old_lp, rewards, token_mask=mask
    )
    out_seq = DapoLoss(token_level_loss=False)(
        log_probs, old_lp, rewards, token_mask=mask
    )
    assert not torch.isclose(out_tok["loss"], out_seq["loss"])


def test_gradient_flows_to_log_probs_only() -> None:
    """Gradients flow to log_probs while advantages remain detached."""
    torch.manual_seed(7)
    log_probs = torch.randn(2, 4, 5, requires_grad=True)
    old_lp = log_probs.detach().clone() + 0.05
    rewards = torch.tensor([[0.0, 1.0, 0.5, 0.2], [1.0, 0.0, 0.3, 0.7]])

    out = DapoLoss()(log_probs, old_lp, rewards)
    out["loss"].backward()

    assert log_probs.grad is not None
    assert torch.isfinite(log_probs.grad).all()
    assert log_probs.grad.abs().sum().item() > 0.0
    assert out["mean_ratio"].item() > 0.0


def test_kl_penalty_behavior() -> None:
    """KL is 0 when kl_coeff=0 and positive when kl_coeff>0 with differing ref_log_probs."""
    torch.manual_seed(11)
    log_probs = torch.randn(4, 6)
    old_lp = log_probs.clone()
    ref_lp = log_probs - 0.3
    rewards = torch.tensor([0.0, 1.0, 0.5, 0.2])

    out_no_kl = DapoLoss(kl_coeff=0.0)(log_probs, old_lp, rewards, ref_log_probs=ref_lp)
    assert out_no_kl["kl"].item() == pytest.approx(0.0)

    out_with_kl = DapoLoss(kl_coeff=0.1)(
        log_probs, old_lp, rewards, ref_log_probs=ref_lp
    )
    assert out_with_kl["kl"].item() > 0.0
    assert out_with_kl["loss"].item() > out_no_kl["loss"].item()


def test_shape_mismatch_raises() -> None:
    """Mismatched log_probs and old_log_probs shapes raise ValueError."""
    loss_fn = DapoLoss()
    with pytest.raises(ValueError):
        loss_fn(torch.zeros(2, 4), torch.zeros(2, 5), torch.tensor([0.0, 1.0]))
    with pytest.raises(ValueError):
        loss_fn(
            torch.zeros(2, 4),
            torch.zeros(2, 4),
            torch.tensor([0.0, 1.0]),
            ref_log_probs=torch.zeros(1, 2, 4),
        )
    with pytest.raises(ValueError):
        loss_fn(
            torch.zeros(2, 4),
            torch.zeros(2, 4),
            torch.tensor([0.0, 1.0]),
            token_mask=torch.ones(2, 5),
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"clip_eps_low": True},
        {"clip_eps_high": False},
        {"kl_coeff": True},
        {"adv_eps": float("nan")},
        {"clip_eps_low": 0.0},
        {"clip_eps_low": 1.0},
        {"clip_eps_high": 0.0},
        {"kl_coeff": -0.1},
    ],
)
def test_init_validation_rejects_invalid_and_bool(kwargs: dict[str, object]) -> None:
    """Invalid bounds, non-finite values, and booleans raise ValueError."""
    with pytest.raises(ValueError):
        DapoLoss(**kwargs)  # type: ignore[arg-type]


def test_all_zero_token_mask_is_finite() -> None:
    """An all-zero token mask produces finite zero loss without dividing by zero."""
    out = DapoLoss()(
        torch.zeros(2, 4),
        torch.zeros(2, 4),
        torch.tensor([0.0, 1.0]),
        token_mask=torch.zeros(2, 4),
    )
    assert torch.isfinite(out["loss"])
    assert out["loss"].item() == pytest.approx(0.0)
