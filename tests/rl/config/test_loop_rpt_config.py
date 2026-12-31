"""Unit tests for LoopRptConfig."""

import pytest
from pydantic import ValidationError

from helion.rl.config.loop_rpt_config import LoopRptConfig


def test_defaults() -> None:
    """Default values match specification."""
    cfg = LoopRptConfig()
    assert cfg.group_size == 8
    assert cfg.num_loops == 4
    assert cfg.noise_std == 0.05
    assert cfg.ema_tau == 0.999
    assert cfg.clip_eps_low == 0.2
    assert cfg.clip_eps_high == 0.28
    assert cfg.exit_entropy_coeff == 0.01
    assert cfg.exit_kl_beta == 0.15
    assert cfg.exit_smooth_eps == 0.05
    assert cfg.grad_clip_norm == 1.0
    assert cfg.seed == 42


def test_frozen_and_extra_forbid() -> None:
    """Config is frozen and rejects unknown fields."""
    cfg = LoopRptConfig()
    with pytest.raises(ValidationError):
        cfg.group_size = 4  # type: ignore[misc]
    with pytest.raises(ValidationError):
        LoopRptConfig(unknown_field=1)  # type: ignore[call-arg]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"group_size": 1},
        {"num_loops": 0},
        {"noise_std": 0.0},
        {"noise_std": -0.1},
        {"ema_tau": -0.01},
        {"ema_tau": 1.01},
        {"clip_eps_low": 0.0},
        {"clip_eps_low": 1.0},
        {"clip_eps_high": 0.0},
        {"clip_eps_high": 1.0},
        {"exit_entropy_coeff": -0.01},
        {"exit_kl_beta": -0.01},
        {"exit_smooth_eps": -0.01},
        {"exit_smooth_eps": 1.01},
        {"grad_clip_norm": -0.1},
    ],
)
def test_range_validation(kwargs: dict[str, object]) -> None:
    """Out-of-range numeric values fail validation."""
    with pytest.raises(ValidationError):
        LoopRptConfig(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "field",
    [
        "group_size",
        "num_loops",
        "noise_std",
        "ema_tau",
        "clip_eps_low",
        "clip_eps_high",
        "exit_entropy_coeff",
        "exit_kl_beta",
        "exit_smooth_eps",
        "grad_clip_norm",
        "seed",
    ],
)
def test_rejects_bool_on_all_numeric_fields(field: str) -> None:
    """Python booleans are rejected on every numeric field."""
    with pytest.raises(ValidationError):
        LoopRptConfig(**{field: True})  # type: ignore[arg-type]
