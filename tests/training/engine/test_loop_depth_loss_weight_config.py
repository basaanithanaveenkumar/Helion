"""Unit tests for LoopDepthLossWeightConfig strict Pydantic validation."""

import math

import pytest
from pydantic import ValidationError

from helion.training.engine.loop_depth_loss_weight_config import LoopDepthLossWeightConfig


def test_defaults_match_spec() -> None:
    """Requirement: LoopDepthLossWeightConfig defaults match the approved spec."""
    cfg = LoopDepthLossWeightConfig()
    assert cfg.enabled is False
    assert cfg.mode == "proportional"
    assert cfg.base_weight == pytest.approx(1.0)
    assert cfg.step_increment == pytest.approx(0.10)
    assert cfg.max_bonus == pytest.approx(0.80)
    assert cfg.custom_weights is None
    assert cfg.normalize_across_step is False
    assert cfg.scale_aux_losses is False


def test_rejects_unknown_fields_and_mutation() -> None:
    """Requirement: StrictModel rejects unknown fields and post-init mutation."""
    with pytest.raises(ValidationError):
        LoopDepthLossWeightConfig(unknown_field=123)  # type: ignore[call-arg]

    cfg = LoopDepthLossWeightConfig()
    with pytest.raises(ValidationError):
        cfg.enabled = True  # type: ignore[misc]


def test_rejects_invalid_mode_and_numeric_bounds() -> None:
    """Requirement: Rejects invalid mode, out-of-bounds values, and non-finite floats."""
    with pytest.raises(ValidationError):
        LoopDepthLossWeightConfig(mode="exponential")  # type: ignore[arg-type]

    for bad_base in (0.0, -0.5, math.nan, math.inf, -math.inf):
        with pytest.raises(ValidationError):
            LoopDepthLossWeightConfig(base_weight=bad_base)

    for bad_inc in (-0.01, math.nan, math.inf, -math.inf):
        with pytest.raises(ValidationError):
            LoopDepthLossWeightConfig(step_increment=bad_inc)

    for bad_bonus in (-0.1, math.nan, math.inf, -math.inf):
        with pytest.raises(ValidationError):
            LoopDepthLossWeightConfig(max_bonus=bad_bonus)


def test_custom_weights_validation_and_custom_map_requirement() -> None:
    """Requirement: custom_weights requires non-empty int>=1 keys and finite >0 values."""
    with pytest.raises(ValidationError):
        LoopDepthLossWeightConfig(mode="custom_map", custom_weights=None)

    for bad_map in (
        {},
        {0: 1.0},
        {-1: 1.0},
        {True: 1.0},
        {False: 1.0},
        {1: 0.0},
        {1: -1.0},
        {1: math.nan},
        {1: math.inf},
    ):
        with pytest.raises(ValidationError):
            LoopDepthLossWeightConfig(
                mode="custom_map",
                custom_weights=bad_map,  # type: ignore[arg-type]
            )

    valid = LoopDepthLossWeightConfig(
        enabled=True,
        mode="custom_map",
        custom_weights={1: 1.0, 4: 1.4, 8: 1.8},
    )
    assert valid.custom_weights == {1: 1.0, 4: 1.4, 8: 1.8}
