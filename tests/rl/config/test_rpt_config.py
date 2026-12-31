"""Unit tests for RptConfig."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from helion.rl.config.rpt_config import RptConfig


def test_default_values_match_table_5() -> None:
    cfg = RptConfig()
    assert cfg.group_size == 8
    assert cfg.temperature == 0.8
    assert cfg.kl_coeff == 0.0
    assert cfg.entropy_coeff == 0.0
    assert cfg.clip_eps == 0.2
    assert cfg.lr == 1e-6
    assert cfg.max_response_tokens == 4096
    assert cfg.dynamic_sampling_enabled is True
    assert cfg.dynamic_sampling_start_step == 500
    assert cfg.prompt_template == "v0"
    assert cfg.reward_mode == "prefix_match"
    assert cfg.proxy_top_k == 16
    assert cfg.entropy_thresholds == (0.5, 1.0, 1.5)
    assert cfg.min_entropy_threshold == 0.5
    assert cfg.grad_clip_norm == 1.0
    assert cfg.seed == 42


def test_forbids_unknown_keys_and_mutation() -> None:
    with pytest.raises(ValidationError):
        RptConfig(unknown_field=123)  # type: ignore[call-arg]

    cfg = RptConfig()
    with pytest.raises(ValidationError):
        cfg.group_size = 16  # type: ignore[misc]


@pytest.mark.parametrize(
    "field",
    [
        "group_size",
        "temperature",
        "kl_coeff",
        "entropy_coeff",
        "clip_eps",
        "lr",
        "max_response_tokens",
        "dynamic_sampling_start_step",
        "proxy_top_k",
        "min_entropy_threshold",
        "grad_clip_norm",
        "seed",
    ],
)
@pytest.mark.parametrize("bad_bool", [True, False])
def test_rejects_booleans_for_numeric_fields(field: str, bad_bool: bool) -> None:
    with pytest.raises(ValidationError):
        RptConfig(**{field: bad_bool})


def test_rejects_booleans_in_entropy_thresholds() -> None:
    with pytest.raises(ValidationError):
        RptConfig(entropy_thresholds=(False, 1.0, 1.5))  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        RptConfig(entropy_thresholds=(0.5, True, 1.5))  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"group_size": 1},
        {"group_size": 0},
        {"temperature": 0.0},
        {"temperature": -0.5},
        {"kl_coeff": -0.01},
        {"clip_eps": 0.0},
        {"clip_eps": 1.0},
        {"clip_eps": -0.1},
        {"clip_eps": 1.5},
        {"entropy_thresholds": (1.0, 1.0, 1.5)},
        {"entropy_thresholds": (1.5, 1.0, 0.5)},
        {"entropy_thresholds": (-0.1, 0.5, 1.0)},
        {"prompt_template": "v7"},
        {"prompt_template": "invalid"},
        {"reward_mode": "unknown"},
    ],
)
def test_rejects_invalid_ranges_and_enums(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        RptConfig(**kwargs)
