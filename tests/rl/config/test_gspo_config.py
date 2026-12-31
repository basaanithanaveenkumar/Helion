"""Unit tests for GspoConfig validation and immutability."""

from typing import Any

import pytest
from pydantic import ValidationError

from helion.rl.config.gspo_config import GspoConfig


def test_gspo_config_defaults() -> None:
    """Default values match the GSPO specification."""
    cfg = GspoConfig()
    assert cfg.group_size == 8
    assert cfg.clip_eps_low == pytest.approx(3e-4)
    assert cfg.clip_eps_high == pytest.approx(4e-4)
    assert cfg.kl_coeff == pytest.approx(0.0)
    assert cfg.adv_eps == pytest.approx(1e-6)
    assert cfg.variant == "sequence"
    assert cfg.grad_clip_norm == pytest.approx(1.0)
    assert cfg.seed == 42


def test_gspo_config_frozen_and_extra_forbid() -> None:
    """Config is immutable and rejects unknown keys."""
    cfg = GspoConfig(variant="token_sg")
    assert cfg.variant == "token_sg"

    with pytest.raises(ValidationError):
        cfg.group_size = 4  # type: ignore[misc]

    with pytest.raises(ValidationError):
        GspoConfig(unknown_field=123)  # type: ignore[call-arg]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"group_size": 1},
        {"group_size": 0},
        {"group_size": -4},
        {"clip_eps_low": 0.0},
        {"clip_eps_low": -1e-4},
        {"clip_eps_low": 1.0},
        {"clip_eps_low": 1.5},
        {"clip_eps_high": 0.0},
        {"clip_eps_high": -1e-4},
        {"clip_eps_high": 1.0},
        {"clip_eps_high": 2.0},
        {"kl_coeff": -0.01},
        {"adv_eps": 0.0},
        {"adv_eps": -1e-6},
        {"grad_clip_norm": -0.1},
        {"variant": "invalid"},
        {"variant": "grpo"},
    ],
)
def test_gspo_config_invalid_bounds_and_variant(kwargs: dict[str, Any]) -> None:
    """Out-of-range numeric bounds and unknown variants raise ValidationError."""
    with pytest.raises(ValidationError):
        GspoConfig(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"group_size": True},
        {"clip_eps_low": True},
        {"clip_eps_high": False},
        {"kl_coeff": False},
        {"adv_eps": True},
        {"grad_clip_norm": True},
        {"seed": True},
    ],
)
def test_gspo_config_rejects_booleans_on_all_numeric_fields(
    kwargs: dict[str, Any],
) -> None:
    """Python booleans are rejected on every numeric field."""
    with pytest.raises(ValidationError):
        GspoConfig(**kwargs)
