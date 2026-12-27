"""Unit tests for WarmupCosine LR schedule (docs/specs/llm_pretrain.md §5 M4)."""

import pytest
import torch
import torch.nn as nn

from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.core.registry import SCHEDULES
from helion.training.schedules.warmup_cosine import WarmupCosine


def test_warmup_cosine_registry_curve_shape_and_bounds() -> None:
    """Requirement: M4 WarmupCosine — linear warmup to base_lr then cosine decay to min_lr."""
    assert SCHEDULES.get("warmup_cosine") is WarmupCosine
    sched = SCHEDULES.build(
        {
            "type": "warmup_cosine",
            "base_lr": 1e-3,
            "total_steps": 100,
            "warmup_fraction": 0.1,
            "min_lr_ratio": 0.1,
        }
    )

    warmup_lrs = [sched.get_lr(s) for s in range(11)]
    for earlier, later in zip(warmup_lrs[:-1], warmup_lrs[1:], strict=True):
        assert later >= earlier - 1e-12
    assert max(warmup_lrs) == pytest.approx(1e-3, rel=1e-5)

    decay_lrs = [sched.get_lr(s) for s in range(10, 101)]
    for earlier, later in zip(decay_lrs[:-1], decay_lrs[1:], strict=True):
        assert later <= earlier + 1e-12

    # Midpoint of cosine decay (step 55 of [10..100]) is 0.5 * (1e-3 + 1e-4) = 5.5e-4.
    assert sched.get_lr(55) == pytest.approx(5.5e-4, abs=3e-5)
    assert sched.get_lr(100) == pytest.approx(1e-4, rel=1e-5)
    assert sched.get_lr(150) == pytest.approx(1e-4, rel=1e-5)


def test_warmup_cosine_zero_warmup_optimizer_step_and_state_roundtrip() -> None:
    """Requirement: M4 WarmupCosine — applies LR to optimizer groups and round-trips state_dict."""
    sched = WarmupCosine(base_lr=2e-3, total_steps=20, warmup_fraction=0.0, min_lr_ratio=0.25)
    assert sched.get_lr(0) == pytest.approx(2e-3, rel=1e-6)
    assert sched.get_lr(20) == pytest.approx(5e-4, rel=1e-6)

    layer = nn.Linear(4, 2)
    optimizer = torch.optim.AdamW(layer.parameters(), lr=1e-5)
    applied_lr = sched.step(optimizer, step=10)
    assert applied_lr == pytest.approx(sched.get_lr(10), rel=1e-7)
    for group in optimizer.param_groups:
        assert group["lr"] == pytest.approx(applied_lr, rel=1e-7)

    saved = sched.state_dict()
    restored = WarmupCosine(base_lr=1e-4, total_steps=5, warmup_fraction=0.2, min_lr_ratio=0.5)
    restored.load_state_dict(saved)
    assert restored.get_lr(10) == pytest.approx(sched.get_lr(10), rel=1e-7)


def test_warmup_cosine_invalid_parameters() -> None:
    """Requirement: M4 WarmupCosine — validates base_lr, total_steps, warmup_fraction, ratio."""
    with pytest.raises((ValueError, ConfigSchemaError)):
        WarmupCosine(base_lr=0.0, total_steps=10)
    with pytest.raises((ValueError, ConfigSchemaError)):
        WarmupCosine(base_lr=1e-3, total_steps=0)
    with pytest.raises((ValueError, ConfigSchemaError)):
        WarmupCosine(base_lr=1e-3, total_steps=10, warmup_fraction=1.0)
    with pytest.raises((ValueError, ConfigSchemaError)):
        WarmupCosine(base_lr=1e-3, total_steps=10, min_lr_ratio=1.5)


def test_warmup_cosine_none_total_steps_holds_base_lr() -> None:
    """total_steps=None holds base_lr constant for unknown-length streaming epochs."""
    sched = WarmupCosine(base_lr=5e-4, total_steps=None, warmup_fraction=0.1, min_lr_ratio=0.1)
    assert sched.get_lr(0) == pytest.approx(5e-4)
    assert sched.get_lr(1000) == pytest.approx(5e-4)
    restored = WarmupCosine(base_lr=1e-4, total_steps=10)
    restored.load_state_dict(sched.state_dict())
    assert restored.total_steps is None
    assert restored.get_lr(50) == pytest.approx(5e-4)


def test_warmup_cosine_explicit_warmup_steps_with_none_total_steps() -> None:
    """warmup_steps ramps linearly to base_lr even when total_steps is None."""
    sched = WarmupCosine(base_lr=1e-3, total_steps=None, warmup_steps=100)
    assert sched.get_lr(0) == pytest.approx(1e-5)
    assert sched.get_lr(49) == pytest.approx(5e-4)
    assert sched.get_lr(99) == pytest.approx(1e-3)
    assert sched.get_lr(500) == pytest.approx(1e-3)


def test_warmup_cosine_wsd_cooldown_and_state_roundtrip() -> None:
    """WSD cooldown decays from base_lr to min_lr when triggered on total_steps=None."""
    sched = WarmupCosine(base_lr=1e-3, total_steps=None, warmup_steps=10, min_lr_ratio=0.1)
    assert sched.get_lr(50) == pytest.approx(1e-3)
    sched.start_cooldown(step=100, cooldown_steps=20)
    assert sched.get_lr(99) == pytest.approx(1e-3)
    assert sched.get_lr(100) == pytest.approx(1e-3)
    assert sched.get_lr(110) == pytest.approx(5.5e-4, rel=1e-5)
    assert sched.get_lr(120) == pytest.approx(1e-4, rel=1e-5)
    assert sched.get_lr(200) == pytest.approx(1e-4, rel=1e-5)
    restored = WarmupCosine(base_lr=1e-4, total_steps=10)
    restored.load_state_dict(sched.state_dict())
    assert restored.get_lr(110) == pytest.approx(5.5e-4, rel=1e-5)
    assert restored.get_lr(120) == pytest.approx(1e-4, rel=1e-5)
