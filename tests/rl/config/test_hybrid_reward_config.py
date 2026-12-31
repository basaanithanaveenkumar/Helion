"""Unit tests for HybridRewardConfig validation and immutability."""

import math

import pytest
from pydantic import ValidationError

from helion.rl.config.hybrid_reward_config import HybridRewardConfig


def test_defaults() -> None:
    """Default configuration values match the hybrid reward specification."""
    cfg = HybridRewardConfig()
    assert cfg.require_format is True
    assert cfg.code_timeout_sec == 2.0
    assert cfg.open_ended_kl_beta == 0.03
    assert cfg.rubric_weights == {"helpfulness": 0.4, "safety": 0.4, "clarity": 0.2}
    assert cfg.strict_binary_verifiable is True


def test_forbids_extra_keys_and_mutation() -> None:
    """Unknown fields are rejected and instances are immutable."""
    with pytest.raises(ValidationError):
        HybridRewardConfig(unknown_field=123)  # type: ignore[call-arg]

    cfg = HybridRewardConfig()
    with pytest.raises(ValidationError):
        cfg.require_format = False  # type: ignore[misc]


@pytest.mark.parametrize("bad_val", [True, False])
def test_rejects_booleans_for_numeric_fields(bad_val: bool) -> None:
    """Booleans are rejected for timeout, KL beta, and rubric weight values."""
    with pytest.raises(ValidationError):
        HybridRewardConfig(code_timeout_sec=bad_val)  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        HybridRewardConfig(open_ended_kl_beta=bad_val)  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        HybridRewardConfig(rubric_weights={"helpfulness": bad_val})  # type: ignore[dict-item]


@pytest.mark.parametrize("bad_timeout", [0.0, -1.5, math.nan, math.inf, -math.inf])
def test_rejects_invalid_code_timeout(bad_timeout: float) -> None:
    """code_timeout_sec must be strictly positive and finite."""
    with pytest.raises(ValidationError):
        HybridRewardConfig(code_timeout_sec=bad_timeout)


@pytest.mark.parametrize("bad_beta", [-0.01, -1.0, math.nan, math.inf, -math.inf])
def test_rejects_invalid_open_ended_kl_beta(bad_beta: float) -> None:
    """open_ended_kl_beta must be non-negative and finite."""
    with pytest.raises(ValidationError):
        HybridRewardConfig(open_ended_kl_beta=bad_beta)


def test_allows_zero_open_ended_kl_beta() -> None:
    """open_ended_kl_beta of 0.0 is valid."""
    cfg = HybridRewardConfig(open_ended_kl_beta=0.0)
    assert cfg.open_ended_kl_beta == 0.0


@pytest.mark.parametrize(
    "bad_weights",
    [
        {},
        {"helpfulness": 0.0},
        {"helpfulness": -0.5, "safety": 1.0},
        {"helpfulness": math.nan},
        {"helpfulness": math.inf},
    ],
)
def test_rejects_invalid_rubric_weights(bad_weights: dict[str, float]) -> None:
    """rubric_weights must be non-empty with strictly positive finite values."""
    with pytest.raises(ValidationError):
        HybridRewardConfig(rubric_weights=bad_weights)
