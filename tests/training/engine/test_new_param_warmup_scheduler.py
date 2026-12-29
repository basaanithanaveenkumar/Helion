"""Tests for NewParamWarmupScheduler freeze, unfreeze, gradient flow, and resume."""

import torch
import torch.nn as nn

from helion.training.engine.new_param_warmup_scheduler import NewParamWarmupScheduler


class _TwoLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.old = nn.Linear(4, 4, bias=False)
        self.new = nn.Linear(4, 4, bias=False)


def test_warmup_trains_only_unmatched_then_unfreezes() -> None:
    model = _TwoLayer()
    sched = NewParamWarmupScheduler(model, ["new.weight"], warmup_steps=2)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)

    for step in (1, 2):
        sched.apply(step)
        assert not model.old.weight.requires_grad
        assert model.new.weight.requires_grad
        opt.zero_grad(set_to_none=True)
        loss = model.new(model.old(torch.ones(2, 4))).sum()
        loss.backward()
        assert model.old.weight.grad is None
        assert model.new.weight.grad is not None
        opt.step()

    sched.apply(3)
    assert model.old.weight.requires_grad
    assert model.new.weight.requires_grad
    opt.zero_grad(set_to_none=True)
    loss = model.new(model.old(torch.ones(2, 4))).sum()
    loss.backward()
    assert model.old.weight.grad is not None
    assert model.new.weight.grad is not None


def test_warmup_state_dict_roundtrip_restores_freeze_on_resume() -> None:
    model = _TwoLayer()
    sched = NewParamWarmupScheduler(model, ["new.weight"], warmup_steps=5)
    sched.apply(2)
    state = sched.state_dict()

    restored_model = _TwoLayer()
    restored = NewParamWarmupScheduler(restored_model, [], warmup_steps=0)
    restored.load_state_dict(state)
    restored.apply(3)
    assert not restored_model.old.weight.requires_grad
    assert restored_model.new.weight.requires_grad

    restored.apply(6)
    assert restored_model.old.weight.requires_grad
