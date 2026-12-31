"""Unit tests for MopdStep multi-domain on-policy distillation pipeline."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn
from torch import Tensor

from helion.rl.config.opd_config import OpdConfig, OpdMode
from helion.rl.pipelines.mopd_step import MopdStep
from helion.rl.policies.specialist_teacher_router import SpecialistTeacherRouter


class _TinyPolicy(nn.Module):
    """Minimal token-sequence policy returning logits (B, T, V)."""

    def __init__(self, vocab_size: int = 16, hidden_dim: int = 8) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_dim)
        self.head = nn.Linear(hidden_dim, vocab_size)

    def forward(self, input_ids: Tensor) -> Tensor:
        return self.head(self.embed(input_ids))


def _make_domain_batches(vocab_size: int = 16) -> dict[str, dict[str, Tensor]]:
    """Build deterministic tiny domain batches for math, code, and chat."""
    gen = torch.Generator().manual_seed(123)
    batches: dict[str, dict[str, Tensor]] = {}
    for domain in ("math", "code", "chat"):
        input_ids = torch.randint(0, vocab_size, (2, 4), generator=gen)
        target_ids = torch.randint(0, vocab_size, (2, 4), generator=gen)
        token_mask = torch.ones((2, 4), dtype=torch.float32)
        batches[domain] = {
            "input_ids": input_ids,
            "target_ids": target_ids,
            "token_mask": token_mask,
        }
    return batches


def _snapshot_state(model: nn.Module) -> dict[str, Tensor]:
    """Clone all state_dict tensors for before/after equality checks."""
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def _assert_expected_telemetry(telemetry: dict[str, float]) -> None:
    """Assert that all expected MOPD telemetry keys exist as finite floats."""
    expected_keys = {
        "opd_loss",
        "opd_mean_advantage",
        "opd_reverse_kl",
        "opd_jsd",
        "opd_forward_kl",
        "opd_domain_loss_math",
        "opd_domain_loss_code",
        "opd_domain_loss_chat",
    }
    assert expected_keys.issubset(telemetry.keys())
    for key in expected_keys:
        assert isinstance(telemetry[key], float)
        assert math.isfinite(telemetry[key])


@pytest.mark.parametrize("mode", ["reverse_kl_advantage", "gkd_jsd", "forward_kl"])
def test_mopd_step_updates_student_freezes_teachers_and_returns_telemetry(
    mode: OpdMode,
) -> None:
    """run_step updates student params, leaves teachers frozen, and returns finite telemetry."""
    torch.manual_seed(0)
    student = _TinyPolicy()
    teachers = {d: _TinyPolicy() for d in ("math", "code", "chat")}
    router = SpecialistTeacherRouter(teachers)
    optimizer = torch.optim.SGD(student.parameters(), lr=0.1)
    step = MopdStep(
        config=OpdConfig(mode=mode), student=student, router=router, optimizer=optimizer
    )
    student_before = _snapshot_state(student)
    teachers_before = {d: _snapshot_state(t) for d, t in teachers.items()}

    telemetry = step.run_step(_make_domain_batches())
    _assert_expected_telemetry(telemetry)

    assert any(not torch.equal(student_before[k], v) for k, v in student.state_dict().items())
    for d, t in teachers.items():
        for k, v in t.state_dict().items():
            assert torch.equal(teachers_before[d][k], v)


def test_mopd_step_domain_weights_scale_loss() -> None:
    """Changing domain_weights scales the resulting weighted opd_loss."""
    batches = _make_domain_batches()

    def _run_with_weights(weights: dict[str, float]) -> float:
        torch.manual_seed(42)
        student = _TinyPolicy()
        teachers = {d: _TinyPolicy() for d in ("math", "code", "chat")}
        router = SpecialistTeacherRouter(teachers)
        optimizer = torch.optim.SGD(student.parameters(), lr=0.01)
        cfg = OpdConfig(mode="gkd_jsd", domain_weights=weights)
        step = MopdStep(config=cfg, student=student, router=router, optimizer=optimizer)
        return step.run_step(batches)["opd_loss"]

    loss_uniform = _run_with_weights({"math": 1.0, "code": 1.0, "chat": 1.0})
    loss_math_heavy = _run_with_weights({"math": 10.0, "code": 0.1, "chat": 0.1})
    assert loss_uniform != pytest.approx(loss_math_heavy)


def test_mopd_step_rejects_empty_or_unknown_domain_batches() -> None:
    """Empty domain_batches raises ValueError; unknown domain raises KeyError."""
    torch.manual_seed(0)
    student = _TinyPolicy()
    router = SpecialistTeacherRouter({"math": _TinyPolicy()})
    optimizer = torch.optim.SGD(student.parameters(), lr=0.01)
    cfg = OpdConfig(domain_weights={"math": 1.0})
    step = MopdStep(config=cfg, student=student, router=router, optimizer=optimizer)

    with pytest.raises(ValueError):
        step.run_step({})

    unknown_batch = {
        "unknown": {
            "input_ids": torch.zeros((1, 3), dtype=torch.long),
            "target_ids": torch.zeros((1, 3), dtype=torch.long),
            "token_mask": torch.ones((1, 3), dtype=torch.float32),
        }
    }
    with pytest.raises(KeyError):
        step.run_step(unknown_batch)
