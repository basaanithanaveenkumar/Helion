"""Unit tests for ScaleRlConfig."""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from helion.rl.config.scale_rl_config import ScaleRlConfig


def test_scale_rl_config_defaults() -> None:
    """Default values match the ScaleRL specification."""
    cfg = ScaleRlConfig()
    assert cfg.r0_min == 0.0
    assert cfg.max_fit_steps == 500
    assert cfg.fit_lr == 0.05
    assert cfg.stages == (
        "cold_start_sft",
        "online_rlvr",
        "multiturn_agentic",
        "hybrid_alignment",
        "opd_consolidation",
    )
    assert cfg.rlvr_max_kl_coeff == 0.01
    assert cfg.alignment_kl_beta == 0.03
    assert cfg.seed == 42


def test_scale_rl_config_forbids_extra_and_mutation() -> None:
    """Config is frozen and rejects unknown fields."""
    with pytest.raises(ValidationError):
        ScaleRlConfig(unknown_field=123)  # type: ignore[call-arg]

    cfg = ScaleRlConfig()
    with pytest.raises(ValidationError):
        cfg.seed = 99  # type: ignore[misc]


@pytest.mark.parametrize(
    "field_name",
    [
        "r0_min",
        "max_fit_steps",
        "fit_lr",
        "rlvr_max_kl_coeff",
        "alignment_kl_beta",
        "seed",
    ],
)
@pytest.mark.parametrize("bad_value", [True, False])
def test_scale_rl_config_rejects_booleans_for_numeric_fields(
    field_name: str,
    bad_value: bool,
) -> None:
    """Boolean values are rejected for all numeric fields."""
    with pytest.raises(ValidationError):
        ScaleRlConfig(**{field_name: bad_value})  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "field_name",
    ["r0_min", "fit_lr", "rlvr_max_kl_coeff", "alignment_kl_beta"],
)
@pytest.mark.parametrize("bad_value", [math.nan, math.inf, -math.inf])
def test_scale_rl_config_rejects_non_finite_floats(
    field_name: str,
    bad_value: float,
) -> None:
    """Non-finite float values (nan, inf, -inf) are rejected."""
    with pytest.raises(ValidationError):
        ScaleRlConfig(**{field_name: bad_value})  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"r0_min": -0.01},
        {"r0_min": 1.0},
        {"r0_min": 1.5},
        {"max_fit_steps": 0},
        {"max_fit_steps": -10},
        {"fit_lr": 0.0},
        {"fit_lr": -0.05},
        {"rlvr_max_kl_coeff": -0.001},
        {"alignment_kl_beta": -0.001},
    ],
)
def test_scale_rl_config_rejects_out_of_range_values(kwargs: dict[str, object]) -> None:
    """Out-of-range numeric values are rejected."""
    with pytest.raises(ValidationError):
        ScaleRlConfig(**kwargs)  # type: ignore[arg-type]


def test_scale_rl_config_allows_zero_kl_coeffs() -> None:
    """Zero KL coefficients are valid."""
    cfg = ScaleRlConfig(rlvr_max_kl_coeff=0.0, alignment_kl_beta=0.0)
    assert cfg.rlvr_max_kl_coeff == 0.0
    assert cfg.alignment_kl_beta == 0.0


@pytest.mark.parametrize(
    "bad_stages",
    [
        (),
        ("",),
        ("cold_start_sft", "   "),
        ("cold_start_sft", "online_rlvr", "cold_start_sft"),
    ],
)
def test_scale_rl_config_rejects_invalid_stages(bad_stages: tuple[str, ...]) -> None:
    """Empty, blank, or duplicate stage names are rejected."""
    with pytest.raises(ValidationError):
        ScaleRlConfig(stages=bad_stages)
