"""Unit tests for RlpConfig validation, defaults, immutability, and bounds."""

import pytest
from pydantic import ValidationError

from helion.rl.config.rlp_config import RlpConfig


def test_rlp_config_defaults() -> None:
    """RlpConfig exposes the exact documented default values."""
    cfg = RlpConfig()
    assert cfg.group_size == 8
    assert cfg.num_positions == 16
    assert cfg.position_sampler == "entropy_top_k"
    assert cfg.entropy_top_frac == pytest.approx(0.2)
    assert cfg.max_thought_tokens == 128
    assert cfg.min_thought_tokens == 1
    assert cfg.dynamic_budget is False
    assert cfg.min_budget_tokens == 32
    assert cfg.lookahead_k == 1
    assert cfg.teacher_mode == "ema"
    assert cfg.ema_tau == pytest.approx(0.999)
    assert cfg.advantage_mode == "unbiased"
    assert cfg.clip_eps_low == pytest.approx(0.2)
    assert cfg.clip_eps_high == pytest.approx(0.28)
    assert cfg.kl_coeff == pytest.approx(0.0)
    assert cfg.lambda_ntp == pytest.approx(0.0)
    assert cfg.truncation_penalty == pytest.approx(0.0)
    assert cfg.temperature == pytest.approx(0.8)
    assert cfg.grad_clip_norm == pytest.approx(1.0)
    assert cfg.seed == 42
    assert cfg.think_start_id is None
    assert cfg.think_end_id is None


def test_rlp_config_forbids_extra_keys_and_is_frozen() -> None:
    """Unknown keys are rejected and attributes cannot be mutated after construction."""
    with pytest.raises(ValidationError):
        RlpConfig(unknown_extra_field=123)  # type: ignore[call-arg]

    cfg = RlpConfig()
    with pytest.raises((ValidationError, TypeError, AttributeError)):
        cfg.group_size = 4  # type: ignore[misc]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("group_size", True),
        ("group_size", False),
        ("num_positions", True),
        ("entropy_top_frac", True),
        ("max_thought_tokens", True),
        ("min_thought_tokens", False),
        ("min_budget_tokens", True),
        ("lookahead_k", True),
        ("ema_tau", False),
        ("clip_eps_low", True),
        ("clip_eps_high", False),
        ("kl_coeff", True),
        ("lambda_ntp", False),
        ("truncation_penalty", True),
        ("temperature", True),
        ("grad_clip_norm", True),
        ("seed", True),
        ("think_start_id", True),
        ("think_end_id", False),
    ],
)
def test_rlp_config_rejects_bool_for_numeric_fields(field: str, value: bool) -> None:
    """Boolean values must be rejected on all integer and float fields."""
    with pytest.raises((ValidationError, ValueError, TypeError)):
        RlpConfig(**{field: value})  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"group_size": 1},
        {"group_size": 0},
        {"num_positions": 0},
        {"num_positions": -1},
        {"entropy_top_frac": 0.0},
        {"entropy_top_frac": -0.1},
        {"entropy_top_frac": 1.01},
        {"min_thought_tokens": 64, "max_thought_tokens": 32},
        {"min_budget_tokens": 129, "max_thought_tokens": 128},
        {"lookahead_k": 0},
        {"lookahead_k": -2},
        {"ema_tau": -0.01},
        {"ema_tau": 1.01},
        {"clip_eps_low": 0.0},
        {"clip_eps_low": 1.0},
        {"clip_eps_high": 0.0},
        {"clip_eps_high": 1.0},
        {"kl_coeff": -0.01},
        {"lambda_ntp": -0.1},
        {"truncation_penalty": -0.5},
        {"grad_clip_norm": -1.0},
        {"temperature": 0.0},
        {"temperature": -0.5},
        {"think_start_id": -1},
        {"think_end_id": -1},
    ],
)
def test_rlp_config_bounds_checks(kwargs: dict[str, object]) -> None:
    """Out-of-bounds parameter values raise ValidationError or ValueError."""
    with pytest.raises((ValidationError, ValueError)):
        RlpConfig(**kwargs)  # type: ignore[arg-type]
