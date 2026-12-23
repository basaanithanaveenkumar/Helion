"""Unit tests for StrictModel Pydantic base configuration class."""

import pytest
from pydantic import ValidationError

from helion.core.strict_model import StrictModel


class _ToyStrictConfig(StrictModel):
    """Sample StrictModel schema for testing extra='forbid' and frozen=True."""

    hidden_dim: int
    activation: str = "silu"


def test_strict_model_accepts_declared_fields_and_defaults() -> None:
    """Requirement: StrictModel — validates declared fields and populates defaults."""
    cfg = _ToyStrictConfig(hidden_dim=64)
    assert cfg.hidden_dim == 64
    assert cfg.activation == "silu"

    parsed = _ToyStrictConfig.model_validate({"hidden_dim": 128, "activation": "gelu"})
    assert parsed.hidden_dim == 128
    assert parsed.activation == "gelu"


def test_strict_model_forbids_extra_fields() -> None:
    """Requirement: StrictModel — extra='forbid' rejects unknown keys."""
    with pytest.raises(ValidationError):
        _ToyStrictConfig(hidden_dim=64, undeclared_flag=True)  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        _ToyStrictConfig.model_validate({"hidden_dim": 64, "typo_key": 1})


def test_strict_model_is_frozen() -> None:
    """Requirement: StrictModel — frozen=True prevents post-init attribute mutation."""
    cfg = _ToyStrictConfig(hidden_dim=64)
    with pytest.raises(ValidationError):
        cfg.hidden_dim = 256  # type: ignore[misc]
    with pytest.raises(ValidationError):
        cfg.activation = "relu"  # type: ignore[misc]
