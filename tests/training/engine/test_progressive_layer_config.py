"""Unit tests for ProgressiveLayerConfig defaults and validation."""

import pytest
from pydantic import ValidationError

from helion.training.engine.progressive_layer_config import ProgressiveLayerConfig


def test_progressive_layer_config_defaults() -> None:
    """Default values match the progressive layer training contract."""
    cfg = ProgressiveLayerConfig()
    assert cfg.enabled is False
    assert cfg.granularity == "auto"
    assert cfg.steps_per_stage == 10000
    assert cfg.upper_sample_fraction == 0.1
    assert cfg.sample_interval_steps == 100
    assert cfg.min_upper_sampled == 1
    assert cfg.freeze_embeddings is False
    assert cfg.freeze_head is False
    assert cfg.seed is None


def test_progressive_layer_config_rejects_extra_keys() -> None:
    """Unknown keys are rejected by extra='forbid'."""
    with pytest.raises(ValidationError):
        ProgressiveLayerConfig(unknown_key=123)  # type: ignore[call-arg]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"steps_per_stage": 0},
        {"steps_per_stage": -5},
        {"sample_interval_steps": 0},
        {"sample_interval_steps": -1},
        {"upper_sample_fraction": -0.01},
        {"upper_sample_fraction": 1.01},
        {"min_upper_sampled": -1},
        {"granularity": "invalid"},
    ],
)
def test_progressive_layer_config_rejects_invalid_values(kwargs: dict[str, object]) -> None:
    """Out-of-range numeric bounds and invalid granularity literals raise ValidationError."""
    with pytest.raises(ValidationError):
        ProgressiveLayerConfig(**kwargs)  # type: ignore[arg-type]
