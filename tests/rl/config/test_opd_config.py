"""Unit tests for OpdConfig validation."""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from helion.rl.config.opd_config import OpdConfig


def test_opd_config_defaults_and_immutability() -> None:
    """Default OpdConfig is valid, frozen, and rejects unknown fields."""
    cfg = OpdConfig()
    assert cfg.mode == "reverse_kl_advantage"
    assert cfg.jsd_beta == pytest.approx(0.5)
    assert cfg.clip_eps == pytest.approx(0.2)
    assert cfg.use_clipping is False
    assert cfg.temperature == pytest.approx(1.0)
    assert cfg.domain_weights == {"math": 1.0, "code": 1.0, "chat": 1.0}
    assert cfg.grad_clip_norm == pytest.approx(1.0)
    assert cfg.seed == 42

    with pytest.raises(ValidationError):
        cfg.mode = "gkd_jsd"  # type: ignore[misc]

    with pytest.raises(ValidationError):
        OpdConfig(unknown_field=123)  # type: ignore[call-arg]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mode": "invalid_mode"},
        {"jsd_beta": 0.0},
        {"jsd_beta": -0.1},
        {"jsd_beta": 1.0},
        {"jsd_beta": 1.5},
        {"clip_eps": 0.0},
        {"clip_eps": -0.2},
        {"clip_eps": 1.0},
        {"clip_eps": 2.0},
        {"temperature": 0.0},
        {"temperature": -1.0},
        {"grad_clip_norm": -0.01},
    ],
)
def test_opd_config_rejects_out_of_range_values(kwargs: dict[str, object]) -> None:
    """Invalid mode and out-of-range numeric hyperparameters raise ValidationError."""
    with pytest.raises(ValidationError):
        OpdConfig(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "domain_weights",
    [
        {},
        {"math": 0.0},
        {"math": -1.0},
        {"math": math.nan},
        {"math": math.inf},
        {"math": -math.inf},
    ],
)
def test_opd_config_rejects_invalid_domain_weights(domain_weights: dict[str, float]) -> None:
    """Empty, non-positive, NaN, or infinite domain_weights raise ValidationError."""
    with pytest.raises(ValidationError):
        OpdConfig(domain_weights=domain_weights)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"jsd_beta": True},
        {"jsd_beta": False},
        {"clip_eps": True},
        {"clip_eps": False},
        {"temperature": True},
        {"temperature": False},
        {"grad_clip_norm": True},
        {"grad_clip_norm": False},
        {"seed": True},
        {"seed": False},
        {"domain_weights": {"math": True}},
        {"domain_weights": {"math": False}},
    ],
)
def test_opd_config_rejects_bool_for_numeric_fields(kwargs: dict[str, object]) -> None:
    """Python bools are rejected for all numeric fields and domain_weights values."""
    with pytest.raises(ValidationError):
        OpdConfig(**kwargs)  # type: ignore[arg-type]
