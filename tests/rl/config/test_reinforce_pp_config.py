"""Unit tests for ReinforcePpConfig validation and immutability."""

import pytest
from pydantic import ValidationError

from helion.rl.config.reinforce_pp_config import ReinforcePpConfig


def test_defaults() -> None:
    """Default configuration matches documented REINFORCE++ defaults."""
    cfg = ReinforcePpConfig()
    assert cfg.mode == "reinforce_pp"
    assert cfg.group_size == 4
    assert cfg.clip_eps == pytest.approx(0.2)
    assert cfg.kl_coeff == pytest.approx(0.01)
    assert cfg.global_adv_norm is True
    assert cfg.reward_clip == pytest.approx(10.0)
    assert cfg.adv_eps == pytest.approx(1e-6)
    assert cfg.grad_clip_norm == pytest.approx(1.0)
    assert cfg.seed == 42


def test_rloo_mode_accepted_and_invalid_mode_rejected() -> None:
    """mode='rloo' is accepted while unknown mode strings are rejected."""
    cfg = ReinforcePpConfig(mode="rloo")
    assert cfg.mode == "rloo"

    with pytest.raises(ValidationError):
        ReinforcePpConfig(mode="grpo")  # type: ignore[arg-type]


def test_extra_forbid_and_frozen_immutability() -> None:
    """Unknown fields are rejected and instances are immutable."""
    with pytest.raises(ValidationError):
        ReinforcePpConfig(unknown_field=123)  # type: ignore[call-arg]

    cfg = ReinforcePpConfig()
    with pytest.raises(ValidationError):
        cfg.clip_eps = 0.3  # type: ignore[misc]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"group_size": 1},
        {"group_size": 0},
        {"clip_eps": 0.0},
        {"clip_eps": -0.1},
        {"clip_eps": 1.0},
        {"clip_eps": 1.5},
        {"kl_coeff": -0.01},
        {"reward_clip": -1.0},
        {"adv_eps": 0.0},
        {"adv_eps": -1e-6},
        {"grad_clip_norm": -0.5},
    ],
)
def test_range_validation(kwargs: dict[str, object]) -> None:
    """Out-of-range numeric fields raise ValidationError."""
    with pytest.raises(ValidationError):
        ReinforcePpConfig(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"group_size": True},
        {"clip_eps": False},
        {"kl_coeff": True},
        {"reward_clip": True},
        {"adv_eps": True},
        {"grad_clip_norm": True},
        {"seed": True},
    ],
)
def test_bool_rejected_on_numeric_fields(kwargs: dict[str, object]) -> None:
    """Boolean values are rejected for all numeric fields."""
    with pytest.raises(ValidationError):
        ReinforcePpConfig(**kwargs)  # type: ignore[arg-type]
