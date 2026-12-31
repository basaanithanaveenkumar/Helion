"""Unit tests for AgenticRlConfig strict Pydantic validation."""

import pytest
from pydantic import ValidationError

from helion.rl.config.agentic_rl_config import AgenticRlConfig


def test_defaults() -> None:
    """Requirement: Default fields match Search-R1 agentic RL specification."""
    cfg = AgenticRlConfig()
    assert cfg.group_size == 8
    assert cfg.max_turns == 6
    assert cfg.mask_observation_tokens is True
    assert cfg.clip_eps_low == pytest.approx(0.2)
    assert cfg.clip_eps_high == pytest.approx(0.28)
    assert cfg.kl_coeff == pytest.approx(0.0)
    assert cfg.adv_eps == pytest.approx(1e-6)
    assert cfg.tool_call_start == "<tool_call>"
    assert cfg.tool_call_end == "</tool_call>"
    assert cfg.tool_response_start == "<tool_response>"
    assert cfg.tool_response_end == "</tool_response>"
    assert cfg.answer_start == "<answer>"
    assert cfg.answer_end == "</answer>"
    assert cfg.grad_clip_norm == pytest.approx(1.0)
    assert cfg.seed == 42


def test_immutability_and_extra_forbid() -> None:
    """Requirement: Config is frozen and rejects unknown extra fields."""
    cfg = AgenticRlConfig()
    with pytest.raises(ValidationError):
        cfg.group_size = 4  # type: ignore[misc]

    with pytest.raises(ValidationError):
        AgenticRlConfig(unknown_field=123)  # type: ignore[call-arg]


@pytest.mark.parametrize(
    "field_name",
    [
        "group_size",
        "max_turns",
        "clip_eps_low",
        "clip_eps_high",
        "kl_coeff",
        "adv_eps",
        "grad_clip_norm",
        "seed",
    ],
)
@pytest.mark.parametrize("bad_bool", [True, False])
def test_rejects_bool_on_numeric_fields(field_name: str, bad_bool: bool) -> None:
    """Requirement: Boolean values are rejected on every numeric field."""
    with pytest.raises(ValidationError):
        AgenticRlConfig(**{field_name: bad_bool})


@pytest.mark.parametrize(
    "kwargs",
    [
        {"group_size": 1},
        {"group_size": 0},
        {"max_turns": 0},
        {"max_turns": -1},
        {"clip_eps_low": 0.0},
        {"clip_eps_low": -0.1},
        {"clip_eps_low": 1.0},
        {"clip_eps_low": 1.2},
        {"clip_eps_high": 0.0},
        {"clip_eps_high": -0.1},
        {"clip_eps_high": 1.0},
        {"clip_eps_high": 1.5},
        {"kl_coeff": -0.01},
        {"adv_eps": 0.0},
        {"adv_eps": -1e-6},
        {"grad_clip_norm": -0.5},
    ],
)
def test_rejects_invalid_ranges(kwargs: dict[str, object]) -> None:
    """Requirement: Out-of-range numeric hyperparameters raise ValidationError."""
    with pytest.raises(ValidationError):
        AgenticRlConfig(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "tag_field",
    [
        "tool_call_start",
        "tool_call_end",
        "tool_response_start",
        "tool_response_end",
        "answer_start",
        "answer_end",
    ],
)
@pytest.mark.parametrize("empty_val", ["", "   "])
def test_rejects_empty_delimiter_tags(tag_field: str, empty_val: str) -> None:
    """Requirement: Delimiter tags must be non-empty strings."""
    with pytest.raises(ValidationError):
        AgenticRlConfig(**{tag_field: empty_val})
