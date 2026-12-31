"""Unit tests for LatentEmaTeacher."""

import pytest
import torch
import torch.nn as nn

from helion.rl.policies.latent_ema_teacher import LatentEmaTeacher


def test_uninitialized_state_and_model_access() -> None:
    """is_initialized starts False and accessing .model before sync_from raises RuntimeError."""
    teacher = LatentEmaTeacher(tau=0.9)
    assert teacher.is_initialized is False
    with pytest.raises(RuntimeError):
        _ = teacher.model


def test_first_sync_creates_detached_copy() -> None:
    """First sync_from creates a deep copy matching weights without sharing storage."""
    torch.manual_seed(0)
    student = nn.Linear(4, 2)
    teacher = LatentEmaTeacher(tau=0.9)

    teacher.sync_from(student)
    assert teacher.is_initialized is True
    for p_s, p_t in zip(student.parameters(), teacher.model.parameters(), strict=True):
        assert torch.equal(p_s.detach(), p_t.detach())
        assert p_s.data_ptr() != p_t.data_ptr()
        assert p_t.requires_grad is False


def test_subsequent_sync_ema_formula_and_extremes() -> None:
    """Subsequent sync_from applies phi = tau * phi + (1 - tau) * theta."""
    student = nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        student.weight.fill_(1.0)

    # tau = 0.75
    teacher = LatentEmaTeacher(tau=0.75)
    teacher.sync_from(student)
    with torch.no_grad():
        student.weight.fill_(5.0)
    teacher.sync_from(student)
    assert torch.allclose(teacher.model.weight, torch.full((2, 2), 0.75 * 1.0 + 0.25 * 5.0))

    # tau = 0.0 copies student exactly
    teacher_copy = LatentEmaTeacher(tau=0.0)
    teacher_copy.sync_from(student)
    with torch.no_grad():
        student.weight.fill_(9.0)
    teacher_copy.sync_from(student)
    assert torch.allclose(teacher_copy.model.weight, torch.full((2, 2), 9.0))

    # tau = 1.0 stays frozen
    teacher_frozen = LatentEmaTeacher(tau=1.0)
    teacher_frozen.sync_from(student)
    with torch.no_grad():
        student.weight.fill_(-3.0)
    teacher_frozen.sync_from(student)
    assert torch.allclose(teacher_frozen.model.weight, torch.full((2, 2), 9.0))


def test_compute_log_evidence_runs_under_no_grad() -> None:
    """compute_log_evidence runs inside torch.no_grad() and does not track gradients."""
    student = nn.Linear(3, 2)
    teacher = LatentEmaTeacher(tau=0.9)
    teacher.sync_from(student)

    x = torch.randn(2, 3, requires_grad=True)
    out = teacher.compute_log_evidence(lambda m: m(x).sum(dim=-1))
    assert out.shape == (2,)
    assert out.requires_grad is False
