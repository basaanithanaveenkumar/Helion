"""Unit tests for GrokfastAdamW optimizer."""

import pytest
import torch
from torch.optim import AdamW

from helion.training.optimizers.grokfast_adamw import GrokfastAdamW


def test_grokfast_adamw_stores_ema_in_state_after_step_one() -> None:
    """GrokfastAdamW initializes and stores grokfast_ema in state[p] after step 1."""
    torch.manual_seed(0)
    param = torch.nn.Parameter(torch.randn(4, 4))
    grad = torch.randn(4, 4)
    param.grad = grad.clone()

    opt = GrokfastAdamW([param], lr=1e-3, grokfast_alpha=0.9, grokfast_lamb=2.0)
    assert param not in opt.state or "grokfast_ema" not in opt.state[param]

    opt.step()
    assert "grokfast_ema" in opt.state[param]
    assert torch.allclose(opt.state[param]["grokfast_ema"], grad)


def test_grokfast_adamw_ema_filtering_matches_reference_formula() -> None:
    """EMA buffer and parameter updates match manual Grokfast filtering + AdamW."""
    alpha = 0.85
    lamb = 1.5
    lr = 1e-2
    betas = (0.9, 0.95)
    weight_decay = 0.05

    torch.manual_seed(42)
    init = torch.randn(6, 4)
    p_grok = torch.nn.Parameter(init.clone())
    p_ref = torch.nn.Parameter(init.clone())

    opt_grok = GrokfastAdamW(
        [p_grok],
        lr=lr,
        betas=betas,
        weight_decay=weight_decay,
        grokfast_alpha=alpha,
        grokfast_lamb=lamb,
    )
    opt_ref = AdamW([p_ref], lr=lr, betas=betas, weight_decay=weight_decay)

    ema_ref: torch.Tensor | None = None
    for _ in range(4):
        raw_grad = torch.randn_like(init)
        p_grok.grad = raw_grad.clone()
        opt_grok.step()

        if ema_ref is None:
            ema_ref = raw_grad.clone()
        else:
            ema_ref = alpha * ema_ref + (1.0 - alpha) * raw_grad
        p_ref.grad = raw_grad + lamb * ema_ref
        opt_ref.step()

        assert torch.allclose(opt_grok.state[p_grok]["grokfast_ema"], ema_ref, atol=1e-6)
        assert torch.allclose(p_grok.detach(), p_ref.detach(), atol=1e-6)


def test_grokfast_adamw_state_dict_roundtrip_preserves_ema() -> None:
    """state_dict() / load_state_dict() round-trip preserves grokfast_ema exactly."""
    torch.manual_seed(7)
    p1 = torch.nn.Parameter(torch.randn(4, 4))
    opt1 = GrokfastAdamW([p1], lr=1e-3, grokfast_alpha=0.95, grokfast_lamb=2.0)

    for _ in range(3):
        p1.grad = torch.randn(4, 4)
        opt1.step()

    saved_state = opt1.state_dict()
    expected_ema = opt1.state[p1]["grokfast_ema"].clone()

    p2 = torch.nn.Parameter(p1.detach().clone())
    opt2 = GrokfastAdamW([p2], lr=1e-3, grokfast_alpha=0.95, grokfast_lamb=2.0)
    opt2.load_state_dict(saved_state)

    assert "grokfast_ema" in opt2.state[p2]
    assert torch.equal(opt2.state[p2]["grokfast_ema"], expected_ema)


@pytest.mark.parametrize(
    ("alpha", "lamb"),
    [
        (-0.01, 2.0),
        (1.0, 2.0),
        (1.5, 2.0),
        (0.98, -0.1),
    ],
)
def test_grokfast_adamw_rejects_invalid_hyperparameters(alpha: float, lamb: float) -> None:
    """Invalid grokfast_alpha (< 0 or >= 1) or grokfast_lamb (< 0) raise ValueError."""
    param = torch.nn.Parameter(torch.zeros(2, 2))
    with pytest.raises(ValueError):
        GrokfastAdamW([param], grokfast_alpha=alpha, grokfast_lamb=lamb)
