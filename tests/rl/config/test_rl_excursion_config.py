"""Unit tests for RlExcursionConfig."""

import pytest
from pydantic import ValidationError

from helion.rl.config.rl_excursion_config import RlExcursionConfig


def test_defaults() -> None:
    """Default values match specification."""
    cfg = RlExcursionConfig()
    assert cfg.rl_weight == 0.5
    assert cfg.ntp_weight == 0.5
    assert cfg.normalize_weights is True
    assert cfg.grad_clip_norm == 1.0
    assert cfg.excursion_every_n_steps == 1


def test_frozen_immutability() -> None:
    """Config instances are immutable."""
    cfg = RlExcursionConfig()
    with pytest.raises(ValidationError):
        cfg.rl_weight = 0.2  # type: ignore[misc]


def test_extra_forbid() -> None:
    """Unknown fields are rejected."""
    with pytest.raises(ValidationError):
        RlExcursionConfig(unknown_field=123)  # type: ignore[call-arg]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"rl_weight": True},
        {"ntp_weight": False},
        {"grad_clip_norm": True},
        {"excursion_every_n_steps": True},
    ],
)
def test_rejects_bool_on_numeric_fields(kwargs: dict[str, object]) -> None:
    """Python booleans are rejected on numeric fields."""
    with pytest.raises(ValidationError):
        RlExcursionConfig(**kwargs)  # type: ignore[arg-type]


def test_rejects_both_weights_zero() -> None:
    """Setting both rl_weight=0.0 and ntp_weight=0.0 fails validation."""
    with pytest.raises(ValidationError):
        RlExcursionConfig(rl_weight=0.0, ntp_weight=0.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"rl_weight": -0.1},
        {"ntp_weight": -0.1},
        {"grad_clip_norm": -1.0},
        {"excursion_every_n_steps": 0},
    ],
)
def test_range_validation(kwargs: dict[str, object]) -> None:
    """Out-of-range numeric values fail validation."""
    with pytest.raises(ValidationError):
        RlExcursionConfig(**kwargs)  # type: ignore[arg-type]
