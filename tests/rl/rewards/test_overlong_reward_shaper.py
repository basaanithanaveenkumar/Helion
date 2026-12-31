"""Unit tests for OverlongRewardShaper (DAPO Eq. 13)."""

import pytest
import torch

from helion.rl.rewards.overlong_reward_shaper import OverlongRewardShaper


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_len": 0, "buffer_len": 1},
        {"max_len": 100, "buffer_len": 0},
        {"max_len": 100, "buffer_len": 101},
        {"max_len": 100, "buffer_len": 20, "penalty_factor": -0.1},
    ],
)
def test_init_validation(kwargs: dict[str, object]) -> None:
    """Invalid constructor parameters raise ValueError."""
    with pytest.raises(ValueError):
        OverlongRewardShaper(**kwargs)  # type: ignore[arg-type]


def test_exact_boundary_values() -> None:
    """Boundary lengths match DAPO Eq. 13 exactly."""
    shaper = OverlongRewardShaper(max_len=100, buffer_len=20, penalty_factor=2.0)
    rewards = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0])
    # threshold = 80, midpoint = 90, max_len = 100, truncated = 110
    lengths = torch.tensor([50, 80, 90, 100, 110])

    out = shaper.shape(rewards, lengths)
    expected_penalties = torch.tensor([0.0, 0.0, -1.0, -2.0, -2.0])
    expected_shaped = rewards + expected_penalties

    assert torch.allclose(out["overlong_penalties"], expected_penalties)
    assert torch.allclose(out["shaped_rewards"], expected_shaped)
    assert out["buffer_hit_frac"].item() == pytest.approx(2.0 / 5.0)
    assert out["truncated_frac"].item() == pytest.approx(1.0 / 5.0)


def test_zero_penalty_factor() -> None:
    """penalty_factor=0.0 leaves rewards unchanged."""
    shaper = OverlongRewardShaper(max_len=100, buffer_len=20, penalty_factor=0.0)
    rewards = torch.tensor([0.5, -0.5, 1.0])
    lengths = torch.tensor([80, 95, 120])

    out = shaper.shape(rewards, lengths)
    assert torch.allclose(out["overlong_penalties"], torch.zeros_like(rewards))
    assert torch.allclose(out["shaped_rewards"], rewards)


def test_2d_group_shape_preserved() -> None:
    """2D (N, G) reward and length tensors preserve shape."""
    torch.manual_seed(0)
    shaper = OverlongRewardShaper(max_len=64, buffer_len=16, penalty_factor=1.0)
    rewards = torch.ones(2, 4)
    lengths = torch.tensor([[32, 48, 56, 64], [70, 40, 52, 65]])

    out = shaper.shape(rewards, lengths)
    assert out["shaped_rewards"].shape == (2, 4)
    assert out["overlong_penalties"].shape == (2, 4)
    assert out["overlong_penalties"][0, 1].item() == pytest.approx(0.0)
    assert out["overlong_penalties"][0, 2].item() == pytest.approx(-0.5)
    assert out["overlong_penalties"][0, 3].item() == pytest.approx(-1.0)
    assert out["overlong_penalties"][1, 0].item() == pytest.approx(-1.0)


def test_shape_mismatch_raises() -> None:
    """Mismatched rewards and lengths shapes raise ValueError."""
    shaper = OverlongRewardShaper(max_len=100, buffer_len=20)
    with pytest.raises(ValueError):
        shaper.shape(torch.ones(2, 3), torch.ones(3, 2))


def test_negative_length_raises() -> None:
    """Negative response lengths raise ValueError."""
    shaper = OverlongRewardShaper(max_len=100, buffer_len=20)
    with pytest.raises(ValueError):
        shaper.shape(torch.ones(3), torch.tensor([10, -1, 20]))
