"""Unit tests for EmaTeacher (ema, frozen, and live modes)."""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from helion.rl.policies.ema_teacher import EmaTeacher


class _TinyDictLm(nn.Module):
    """Minimal LM returning {'logits': (B, T, V)}."""

    def __init__(self, vocab_size: int = 16, dim: int = 8) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, dim)
        self.head = nn.Linear(dim, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"logits": self.head(self.embed(input_ids))}


class _TinyTensorLm(nn.Module):
    """Minimal LM returning logits tensor (B, T, V) directly."""

    def __init__(self, vocab_size: int = 16, dim: int = 8) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, dim)
        self.head = nn.Linear(dim, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(input_ids))


def test_ema_teacher_lazy_init_and_eval_no_grad() -> None:
    """teacher_model is None before first call, then becomes an eval/no-grad deep copy."""
    torch.manual_seed(0)
    student = _TinyDictLm()
    student.train()
    teacher = EmaTeacher(mode="ema", tau=0.9)

    assert teacher.teacher_model is None

    teacher.ensure_initialized(student)
    assert teacher.teacher_model is not None
    assert teacher.teacher_model is not student
    assert not teacher.teacher_model.training
    for param in teacher.teacher_model.parameters():
        assert param.requires_grad is False


def test_ema_teacher_update_modes() -> None:
    """update() applies phi = tau * phi + (1 - tau) * theta for ema, no-op for frozen/live."""
    torch.manual_seed(1)
    student = _TinyDictLm()
    with torch.no_grad():
        for p in student.parameters():
            p.fill_(1.0)

    # EMA mode
    ema_teacher = EmaTeacher(mode="ema", tau=0.75)
    ema_teacher.ensure_initialized(student)

    # Frozen mode
    frozen_teacher = EmaTeacher(mode="frozen", tau=0.75)
    frozen_teacher.ensure_initialized(student)

    # Live mode
    live_teacher = EmaTeacher(mode="live", tau=0.75)

    with torch.no_grad():
        for p in student.parameters():
            p.fill_(5.0)

    ema_teacher.update(student)
    frozen_teacher.update(student)
    live_teacher.update(student)

    expected_ema = 0.75 * 1.0 + 0.25 * 5.0
    assert ema_teacher.teacher_model is not None
    for p in ema_teacher.teacher_model.parameters():
        torch.testing.assert_close(p, torch.full_like(p, expected_ema))

    assert frozen_teacher.teacher_model is not None
    for p in frozen_teacher.teacher_model.parameters():
        torch.testing.assert_close(p, torch.full_like(p, 1.0))

    assert live_teacher.teacher_model is None


@pytest.mark.parametrize("lookahead_k", [1, 3])
@pytest.mark.parametrize("model_cls", [_TinyDictLm, _TinyTensorLm])
def test_ema_teacher_log_evidence_matches_manual_log_softmax(
    lookahead_k: int,
    model_cls: type[nn.Module],
) -> None:
    """log_evidence returns no-grad FP32 (B, M) summing k target token log-probs."""
    torch.manual_seed(42)
    student = model_cls(vocab_size=12, dim=6)
    input_ids = torch.randint(0, 12, (2, 8))
    positions = torch.tensor([[1, 4], [2, 5]], dtype=torch.long)

    teacher = EmaTeacher(mode="ema", tau=0.99)
    evidence = teacher.log_evidence(student, input_ids, positions, lookahead_k=lookahead_k)

    assert evidence.shape == (2, 2)
    assert evidence.dtype == torch.float32
    assert evidence.requires_grad is False

    # Compute expected manually from student (teacher was just initialized from student).
    with torch.no_grad():
        out = student(input_ids)
        logits = out["logits"] if isinstance(out, dict) else out
        log_probs = F.log_softmax(logits.float(), dim=-1)
        expected = torch.zeros((2, 2), dtype=torch.float32)
        for b in range(2):
            for m in range(2):
                pos = int(positions[b, m].item())
                total = 0.0
                for offset in range(lookahead_k):
                    target = int(input_ids[b, pos + offset].item())
                    total += float(log_probs[b, pos - 1 + offset, target].item())
                expected[b, m] = total

    torch.testing.assert_close(evidence, expected, atol=1e-5, rtol=1e-5)
