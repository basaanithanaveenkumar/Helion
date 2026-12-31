"""Unit tests for DapoConfig validation and immutability."""

import pytest
from pydantic import ValidationError

from helion.rl.config.dapo_config import DapoConfig


def test_defaults() -> None:
    """Default configuration matches the DAPO specification."""
    cfg = DapoConfig()
    assert cfg.group_size == 8
    assert cfg.clip_eps_low == pytest.approx(0.2)
    assert cfg.clip_eps_high == pytest.approx(0.28)
    assert cfg.kl_coeff == pytest.approx(0.0)
    assert cfg.adv_eps == pytest.approx(1e-6)
    assert cfg.dynamic_sampling is True
    assert cfg.overlong_max_len == 4096
    assert cfg.overlong_buffer_len == 512
    assert cfg.overlong_penalty_factor == pytest.approx(1.0)
    assert cfg.token_level_loss is True
    assert cfg.grad_clip_norm == pytest.approx(1.0)
    assert cfg.seed == 42


def test_custom_overrides() -> None:
    """Valid custom overrides are accepted."""
    cfg = DapoConfig(
        group_size=4,
        clip_eps_low=0.15,
        clip_eps_high=0.35,
        kl_coeff=0.05,
        adv_eps=1e-5,
        dynamic_sampling=False,
        overlong_max_len=1024,
        overlong_buffer_len=1024,
        overlong_penalty_factor=0.0,
        token_level_loss=False,
        grad_clip_norm=0.5,
        seed=7,
    )
    assert cfg.group_size == 4
    assert cfg.clip_eps_high == pytest.approx(0.35)
    assert cfg.overlong_buffer_len == 1024
    assert cfg.dynamic_sampling is False
    assert cfg.token_level_loss is False
    assert cfg.seed == 7


def test_extra_key_rejected() -> None:
    """Unknown configuration fields are forbidden."""
    with pytest.raises(ValidationError):
        DapoConfig(unknown_param=123)  # type: ignore[call-arg]


def test_frozen_immutability() -> None:
    """Mutating a field on a constructed DapoConfig raises ValidationError."""
    cfg = DapoConfig()
    with pytest.raises(ValidationError):
        cfg.group_size = 16  # type: ignore[misc]


@pytest.mark.parametrize(
    "field,value",
    [
        ("group_size", True),
        ("group_size", False),
        ("clip_eps_low", True),
        ("clip_eps_high", True),
        ("kl_coeff", False),
        ("adv_eps", True),
        ("overlong_max_len", True),
        ("overlong_buffer_len", True),
        ("overlong_penalty_factor", False),
        ("grad_clip_norm", True),
        ("seed", True),
        ("seed", False),
    ],
)
def test_bool_rejected_on_numeric_fields(field: str, value: bool) -> None:
    """Booleans must not be coerced into numeric fields."""
    with pytest.raises(ValidationError):
        DapoConfig(**{field: value})


@pytest.mark.parametrize(
    "kwargs",
    [
        {"group_size": 1},
        {"group_size": 0},
        {"clip_eps_low": 0.0},
        {"clip_eps_low": -0.1},
        {"clip_eps_low": 1.0},
        {"clip_eps_high": 0.0},
        {"clip_eps_high": -0.2},
        {"kl_coeff": -0.01},
        {"adv_eps": 0.0},
        {"overlong_max_len": 0},
        {"overlong_buffer_len": 0},
        {"overlong_max_len": 512, "overlong_buffer_len": 513},
        {"overlong_penalty_factor": -0.5},
        {"grad_clip_norm": -1.0},
    ],
)
def test_range_bounds_enforced(kwargs: dict[str, object]) -> None:
    """Out-of-range numeric values and cross-field violations fail validation."""
    with pytest.raises(ValidationError):
        DapoConfig(**kwargs)
