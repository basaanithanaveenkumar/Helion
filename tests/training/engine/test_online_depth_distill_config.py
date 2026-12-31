"""Unit tests for OnlineDepthDistillConfig strict Pydantic model."""

import pytest
from pydantic import ValidationError

from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.training.engine.online_depth_distill_config import OnlineDepthDistillConfig


def test_online_depth_distill_config_defaults() -> None:
    """Default field values match the online depth self-distillation spec."""
    cfg = OnlineDepthDistillConfig()
    assert cfg.enabled is False
    assert cfg.schedule_mode == "every_n_steps"
    assert cfg.every_n_steps == 20
    assert cfg.start_step is None
    assert cfg.student_loops == 1
    assert cfg.teacher_loops == 8
    assert cfg.compare_loops == [1, 2, 4, 6, 8]
    assert cfg.min_loss_improvement_pct == 5.0
    assert cfg.min_ppl_improvement_pct == 15.0
    assert cfg.kl_mode == "forward"
    assert cfg.temperature == 1.0
    assert cfg.distill_weight == 0.5
    assert cfg.keep_student_ce is True
    assert cfg.chunk_size == 1024


def test_online_depth_distill_config_rejects_extra_and_mutation() -> None:
    """StrictModel rejects unknown keys and post-construction mutation."""
    with pytest.raises((ValidationError, ConfigSchemaError)):
        OnlineDepthDistillConfig(unknown_field=1)  # type: ignore[call-arg]

    cfg = OnlineDepthDistillConfig()
    with pytest.raises(ValidationError):
        cfg.enabled = True  # type: ignore[misc]


def test_online_depth_distill_config_validates_loop_bounds() -> None:
    """Validates student_loops, teacher_loops > student_loops, and compare_loops."""
    valid = OnlineDepthDistillConfig(
        student_loops=2, teacher_loops=6, compare_loops=[1, 2, 4, 6]
    )
    assert valid.student_loops == 2
    assert valid.teacher_loops == 6

    bad_cases = [
        {"student_loops": 0},
        {"teacher_loops": 1, "student_loops": 1, "compare_loops": [1, 2]},
        {"teacher_loops": 2, "student_loops": 4, "compare_loops": [2, 4]},
        {"compare_loops": [1]},
        {"compare_loops": [0, 1, 8]},
        {"compare_loops": [1, 1, 8]},
        {"compare_loops": [2, 4, 8]},
        {"compare_loops": [1, 2, 4]},
    ]
    for kwargs in bad_cases:
        with pytest.raises((ValidationError, ConfigSchemaError)):
            OnlineDepthDistillConfig(**kwargs)


def test_online_depth_distill_config_validates_schedule_and_thresholds() -> None:
    """Validates schedule_mode, every_n_steps, start_step, and improvement thresholds."""
    for mode in ("every_step", "every_n_steps", "cooldown_only"):
        cfg = OnlineDepthDistillConfig(schedule_mode=mode, start_step=0)
        assert cfg.schedule_mode == mode

    bad_cases = [
        {"schedule_mode": "invalid"},
        {"every_n_steps": 0},
        {"start_step": -1},
        {"min_loss_improvement_pct": -0.1},
        {"min_loss_improvement_pct": 100.0},
        {"min_ppl_improvement_pct": -1.0},
        {"min_ppl_improvement_pct": 100.0},
    ]
    for kwargs in bad_cases:
        with pytest.raises((ValidationError, ConfigSchemaError)):
            OnlineDepthDistillConfig(**kwargs)


def test_online_depth_distill_config_validates_kl_and_chunk_params() -> None:
    """Validates kl_mode, temperature, distill_weight, and chunk_size."""
    cfg = OnlineDepthDistillConfig(
        kl_mode="reverse", temperature=2.0, distill_weight=0.0, chunk_size=1
    )
    assert cfg.kl_mode == "reverse"
    assert cfg.distill_weight == 0.0

    for kwargs in (
        {"kl_mode": "js"},
        {"temperature": 0.0},
        {"temperature": -1.0},
        {"distill_weight": -0.1},
        {"chunk_size": 0},
    ):
        with pytest.raises((ValidationError, ConfigSchemaError)):
            OnlineDepthDistillConfig(**kwargs)
