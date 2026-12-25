"""Unit tests for DepthDistillConfig."""

import pytest
from pydantic import ValidationError

from helion.training.engine.depth_distill_config import DepthDistillConfig


def test_depth_distill_config_defaults() -> None:
    """Default values are valid and match expected baseline hyperparameters."""
    cfg = DepthDistillConfig()
    assert cfg.student_loops == 1
    assert cfg.teacher_loops == 4
    assert cfg.temperature == 1.0
    assert cfg.distill_weight == 1.0
    assert cfg.ce_weight == 0.0


def test_depth_distill_config_teacher_less_than_student_raises() -> None:
    """Setting teacher_loops < student_loops raises a Pydantic ValidationError."""
    with pytest.raises(ValidationError, match="teacher_loops"):
        DepthDistillConfig(student_loops=3, teacher_loops=2)


def test_depth_distill_config_from_yaml() -> None:
    """The shipped helion_800m_dory.yaml config loads and validates cleanly."""
    cfg = DepthDistillConfig.from_yaml("configs/training/depth_distill/helion_800m_dory.yaml")
    assert cfg.teacher_loops >= cfg.student_loops
    assert cfg.temperature > 0.0
    assert cfg.model_config_path is not None
