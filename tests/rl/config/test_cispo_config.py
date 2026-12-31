"""Unit tests for MiniMax-M1 CispoConfig validation."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from helion.rl.config.cispo_config import CispoConfig


def test_cispo_config_defaults() -> None:
    """Default hyperparameters match the MiniMax-M1 CISPO specification."""
    cfg = CispoConfig()
    assert cfg.group_size == 8
    assert cfg.clip_eps_low == pytest.approx(1.0)
    assert cfg.clip_eps_high == pytest.approx(0.28)
    assert cfg.kl_coeff == pytest.approx(0.0)
    assert cfg.adv_eps == pytest.approx(1e-6)
    assert cfg.fp32_lm_head is True
    assert cfg.grad_clip_norm == pytest.approx(1.0)
    assert cfg.seed == 42


def test_cispo_config_frozen_and_forbids_extra_fields() -> None:
    """CispoConfig is immutable and rejects unknown fields."""
    with pytest.raises(ValidationError):
        CispoConfig(unknown_field=123)  # type: ignore[call-arg]

    cfg = CispoConfig()
    with pytest.raises(ValidationError):
        cfg.clip_eps_high = 0.5  # type: ignore[misc]


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("group_size", 1),
        ("group_size", 0),
        ("group_size", -4),
        ("clip_eps_low", -0.01),
        ("clip_eps_high", 0.0),
        ("clip_eps_high", -0.2),
        ("kl_coeff", -1e-4),
        ("adv_eps", 0.0),
        ("adv_eps", -1e-6),
        ("grad_clip_norm", -0.5),
    ],
)
def test_cispo_config_range_validation_rejects_invalid_values(
    field: str, bad_value: float | int
) -> None:
    """Out-of-range numeric hyperparameters raise ValidationError."""
    with pytest.raises(ValidationError):
        CispoConfig(**{field: bad_value})


def test_cispo_config_accepts_boundary_valid_values() -> None:
    """Boundary values allowed by the schema construct cleanly."""
    cfg = CispoConfig(
        group_size=2,
        clip_eps_low=0.0,
        clip_eps_high=0.01,
        kl_coeff=0.0,
        adv_eps=1e-9,
        fp32_lm_head=False,
        grad_clip_norm=0.0,
        seed=0,
    )
    assert cfg.group_size == 2
    assert cfg.clip_eps_low == pytest.approx(0.0)
    assert cfg.grad_clip_norm == pytest.approx(0.0)
    assert cfg.fp32_lm_head is False


@pytest.mark.parametrize(
    "field",
    [
        "group_size",
        "clip_eps_low",
        "clip_eps_high",
        "kl_coeff",
        "adv_eps",
        "grad_clip_norm",
        "seed",
    ],
)
@pytest.mark.parametrize("bool_value", [True, False])
def test_cispo_config_rejects_bool_for_all_numeric_fields(
    field: str, bool_value: bool
) -> None:
    """Booleans are explicitly rejected on every numeric field."""
    with pytest.raises(ValidationError):
        CispoConfig(**{field: bool_value})
