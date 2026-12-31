"""Unit tests for SpecialistTeacherRouter."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from helion.rl.policies.specialist_teacher_router import SpecialistTeacherRouter


class _TinyTeacher(nn.Module):
    """Minimal embedding-to-vocab teacher model for fast CPU tests."""

    def __init__(self, vocab_size: int = 16, hidden_dim: int = 8) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_dim)
        self.head = nn.Linear(hidden_dim, vocab_size)

    def forward(self, input_ids: Tensor) -> Tensor:
        return self.head(self.embed(input_ids))


def test_router_rejects_empty_teachers() -> None:
    """Passing an empty teachers dict raises ValueError."""
    with pytest.raises(ValueError):
        SpecialistTeacherRouter({})


def test_router_freezes_teachers_and_preserves_domain_order() -> None:
    """Registered teachers are switched to eval() with requires_grad=False in insertion order."""
    torch.manual_seed(0)
    t_math = _TinyTeacher()
    t_code = _TinyTeacher()
    t_math.train()
    t_code.train()

    router = SpecialistTeacherRouter({"math": t_math, "code": t_code})

    assert router.domains == ("math", "code")
    for teacher in (t_math, t_code):
        assert teacher.training is False
        for param in teacher.parameters():
            assert param.requires_grad is False


def test_route_logits_and_route_log_probs_match_manual() -> None:
    """route_logits returns detached (B, T, V) and route_log_probs matches manual gather."""
    torch.manual_seed(7)
    t_math = _TinyTeacher(vocab_size=12, hidden_dim=6)
    router = SpecialistTeacherRouter({"math": t_math})

    input_ids = torch.randint(0, 12, (2, 5))
    target_ids = torch.randint(0, 12, (2, 5))
    temp = 1.5

    logits = router.route_logits("math", input_ids)
    assert logits.shape == (2, 5, 12)
    assert logits.requires_grad is False

    log_probs = router.route_log_probs("math", input_ids, target_ids, temperature=temp)
    expected = F.log_softmax(logits / temp, dim=-1).gather(
        dim=-1, index=target_ids.unsqueeze(-1)
    ).squeeze(-1)
    assert log_probs.shape == (2, 5)
    assert log_probs.requires_grad is False
    assert torch.allclose(log_probs, expected, atol=1e-6)


def test_router_unknown_domain_raises_key_error() -> None:
    """Unknown domain raises KeyError for both route_logits and route_log_probs."""
    router = SpecialistTeacherRouter({"math": _TinyTeacher()})
    input_ids = torch.zeros((1, 3), dtype=torch.long)
    target_ids = torch.zeros((1, 3), dtype=torch.long)

    with pytest.raises(KeyError):
        router.route_logits("unknown", input_ids)

    with pytest.raises(KeyError):
        router.route_log_probs("unknown", input_ids, target_ids)
