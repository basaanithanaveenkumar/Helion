"""Unit tests for ParallelExcursionStep."""

import pytest
import torch
import torch.nn as nn

from helion.rl.config.rl_excursion_config import RlExcursionConfig
from helion.rl.pipelines.parallel_excursion_step import ParallelExcursionStep


def _make_linear_model() -> nn.Linear:
    """Create a deterministic tiny linear model on CPU."""
    torch.manual_seed(0)
    return nn.Linear(4, 2, bias=True)


def test_same_snapshot_guarantee() -> None:
    """Model parameters are bit-for-bit identical inside rl_loss_fn and ntp_loss_fn."""
    model = _make_linear_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    cfg = RlExcursionConfig(rl_weight=0.5, ntp_weight=0.5, grad_clip_norm=0.0)
    step = ParallelExcursionStep(cfg, model, optimizer)

    snapshots: list[list[torch.Tensor]] = []
    x = torch.ones(2, 4)

    def rl_loss_fn() -> torch.Tensor:
        snapshots.append([p.detach().clone() for p in model.parameters()])
        return model(x).sum()

    def ntp_loss_fn() -> torch.Tensor:
        snapshots.append([p.detach().clone() for p in model.parameters()])
        return (model(x) ** 2).mean()

    step.run_step(rl_loss_fn, ntp_loss_fn, step_idx=0)
    assert len(snapshots) == 2
    for p_rl, p_ntp in zip(snapshots[0], snapshots[1], strict=True):
        assert torch.equal(p_rl, p_ntp)


def test_combined_gradient_normalized_and_unnormalized() -> None:
    """Combined gradient equals w_rl * g_rl + w_ntp * g_ntp (normalized or raw)."""
    for normalize in (True, False):
        model = _make_linear_model()
        w0 = model.weight.detach().clone()
        b0 = model.bias.detach().clone()
        lr = 0.1
        optimizer = torch.optim.SGD(model.parameters(), lr=lr)
        cfg = RlExcursionConfig(
            rl_weight=0.3,
            ntp_weight=0.9,
            normalize_weights=normalize,
            grad_clip_norm=0.0,
        )
        step = ParallelExcursionStep(cfg, model, optimizer)

        x_rl = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
        x_ntp = torch.tensor([[4.0, 3.0, 2.0, 1.0]])

        # Reference gradients at identical snapshot
        model.zero_grad()
        model(x_rl).sum().backward()
        g_rl_w = model.weight.grad.detach().clone()
        g_rl_b = model.bias.grad.detach().clone()

        model.zero_grad()
        model(x_ntp).sum().backward()
        g_ntp_w = model.weight.grad.detach().clone()
        g_ntp_b = model.bias.grad.detach().clone()

        w_rl, w_ntp = (0.3 / 1.2, 0.9 / 1.2) if normalize else (0.3, 0.9)
        expected_w = w0 - lr * (w_rl * g_rl_w + w_ntp * g_ntp_w)
        expected_b = b0 - lr * (w_rl * g_rl_b + w_ntp * g_ntp_b)

        step.run_step(
            lambda m=model, x=x_rl: m(x).sum(),
            lambda m=model, x=x_ntp: m(x).sum(),
            step_idx=0,
        )
        assert torch.allclose(model.weight.detach(), expected_w, atol=1e-6)
        assert torch.allclose(model.bias.detach(), expected_b, atol=1e-6)


def test_single_branch_only_parameters_receive_weighted_gradient() -> None:
    """Parameters touched by only one branch still receive that branch's weighted grad."""
    class TwoHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.rl_param = nn.Parameter(torch.tensor([1.0]))
            self.ntp_param = nn.Parameter(torch.tensor([2.0]))

    model = TwoHead()
    lr = 0.1
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    cfg = RlExcursionConfig(rl_weight=0.25, ntp_weight=0.75, grad_clip_norm=0.0)
    step = ParallelExcursionStep(cfg, model, optimizer)

    step.run_step(lambda: (model.rl_param * 2.0).sum(), lambda: (model.ntp_param * 4.0).sum())
    assert torch.allclose(model.rl_param.detach(), torch.tensor([1.0 - lr * 0.25 * 2.0]))
    assert torch.allclose(model.ntp_param.detach(), torch.tensor([2.0 - lr * 0.75 * 4.0]))


def test_excursion_every_n_steps_schedule() -> None:
    """Skips RL on off-schedule steps and runs RL on schedule."""
    model = _make_linear_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    cfg = RlExcursionConfig(excursion_every_n_steps=3, grad_clip_norm=0.0)
    step = ParallelExcursionStep(cfg, model, optimizer)

    rl_calls = 0
    x = torch.ones(1, 4)

    def rl_fn() -> torch.Tensor:
        nonlocal rl_calls
        rl_calls += 1
        return model(x).sum()

    def ntp_fn() -> torch.Tensor:
        return model(x).sum()

    m0 = step.run_step(rl_fn, ntp_fn, step_idx=0)
    m1 = step.run_step(rl_fn, ntp_fn, step_idx=1)
    m2 = step.run_step(rl_fn, ntp_fn, step_idx=2)
    m3 = step.run_step(rl_fn, ntp_fn, step_idx=3)

    assert m0["excursion_active"] == 1.0
    assert m1["excursion_active"] == 0.0
    assert m2["excursion_active"] == 0.0
    assert m3["excursion_active"] == 1.0
    assert rl_calls == 2


def test_excursion_grad_cosine_aligned_and_opposing() -> None:
    """excursion_grad_cosine is +1.0 for aligned grads and -1.0 for opposing grads."""
    model = _make_linear_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    cfg = RlExcursionConfig(grad_clip_norm=0.0)
    step = ParallelExcursionStep(cfg, model, optimizer)
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0]])

    aligned = step.run_step(lambda: model(x).sum(), lambda: (2.0 * model(x)).sum(), step_idx=0)
    assert aligned["excursion_grad_cosine"] == pytest.approx(1.0, abs=1e-5)

    opposing = step.run_step(lambda: model(x).sum(), lambda: (-model(x)).sum(), step_idx=0)
    assert opposing["excursion_grad_cosine"] == pytest.approx(-1.0, abs=1e-5)
