"""Unit tests for the Muon optimizer and 5-step Newton-Schulz orthogonalization."""

import math

import pytest
import torch

from helion.training.optimizers.muon import Muon


@pytest.mark.parametrize("shape", [(8, 16), (16, 8)])
def test_newton_schulz_orthogonalizes_2d_matrix(shape: tuple[int, int]) -> None:
    """5-step Newton-Schulz compresses singular values near 1 with bounded Gram error."""
    gen = torch.Generator().manual_seed(7)
    u_mat, _, vh_mat = torch.linalg.svd(torch.randn(*shape, generator=gen), full_matrices=False)
    rank = min(shape)
    ill_scales = torch.linspace(0.05, 1.0, steps=rank)
    grad = (u_mat * ill_scales) @ vh_mat

    param = torch.nn.Parameter(torch.zeros(*shape))
    param.grad = grad.clone()
    opt = Muon(
        [{"params": [param], "use_muon": True}],
        lr=1.0,
        momentum=0.0,
        nesterov=False,
        ns_steps=5,
        weight_decay=0.0,
    )
    opt.step()

    scale = math.sqrt(max(1.0, shape[0] / shape[1]))
    ortho = (-param.detach() / scale).float()
    sv = torch.linalg.svdvals(ortho)
    assert torch.all((sv > 0.5) & (sv < 1.35))
    gram = ortho @ ortho.T if shape[0] <= shape[1] else ortho.T @ ortho
    eye = torch.eye(rank)
    assert float(torch.linalg.norm(gram - eye).item()) < 2.0
    off_diag = gram - torch.diag(torch.diag(gram))
    assert float(off_diag.abs().max().item()) < 0.35


def test_muon_updates_both_muon_and_adamw_groups() -> None:
    """Muon updates 2D use_muon=True weights and AdamW updates use_muon=False params."""
    gen = torch.Generator().manual_seed(11)
    weight = torch.nn.Parameter(torch.randn(6, 4, generator=gen))
    embed = torch.nn.Parameter(torch.randn(5, 4, generator=gen))
    bias = torch.nn.Parameter(torch.zeros(6))
    w_before, e_before, b_before = weight.detach().clone(), embed.detach().clone(), bias.clone()

    weight.grad = torch.randn(6, 4, generator=gen)
    embed.grad = torch.randn(5, 4, generator=gen)
    bias.grad = torch.ones(6)
    opt = Muon(
        [
            {"params": [weight], "use_muon": True, "lr": 0.02, "weight_decay": 0.01},
            {"params": [embed], "use_muon": False, "lr": 1e-2, "weight_decay": 0.01},
            {"params": [bias], "use_muon": False, "lr": 1e-2, "weight_decay": 0.0},
        ],
        lr=0.02,
        adamw_lr=1e-2,
    )
    opt.step()

    assert not torch.allclose(weight, w_before)
    assert not torch.allclose(embed, e_before)
    assert not torch.allclose(bias, b_before)
    assert "momentum_buffer" in opt.state[weight]
    assert "exp_avg" in opt.state[embed]
    assert "exp_avg" in opt.state[bias]


def test_muon_decreases_linear_regression_loss() -> None:
    """Muon + AdamW bias jointly decrease MSE loss on a deterministic linear problem."""
    gen = torch.Generator().manual_seed(42)
    features = torch.randn(32, 6, generator=gen)
    true_w = torch.randn(4, 6, generator=gen)
    true_b = torch.tensor([0.5, -0.3, 0.2, -0.1])
    targets = features @ true_w.T + true_b

    linear = torch.nn.Linear(6, 4)
    torch.nn.init.zeros_(linear.weight)
    torch.nn.init.zeros_(linear.bias)
    opt = Muon(
        [
            {"params": [linear.weight], "use_muon": True, "lr": 0.05, "weight_decay": 0.0},
            {"params": [linear.bias], "use_muon": False, "lr": 0.05, "weight_decay": 0.0},
        ],
        lr=0.05,
        adamw_lr=0.05,
    )

    initial_loss = float(torch.nn.functional.mse_loss(linear(features), targets).item())
    final_loss = initial_loss
    for _ in range(25):
        opt.zero_grad()
        loss = torch.nn.functional.mse_loss(linear(features), targets)
        loss.backward()
        opt.step()
        final_loss = float(loss.item())
    assert final_loss < initial_loss * 0.5


def test_muon_handles_none_gradients_and_closure() -> None:
    """Parameters with grad=None remain untouched while closure return value is forwarded."""
    p_muon = torch.nn.Parameter(torch.ones(4, 4))
    p_adam = torch.nn.Parameter(torch.ones(4))
    opt = Muon(
        [
            {"params": [p_muon], "use_muon": True},
            {"params": [p_adam], "use_muon": False},
        ]
    )
    out = opt.step(closure=lambda: 1.25)
    assert out == 1.25
    assert torch.equal(p_muon, torch.ones(4, 4))
    assert torch.equal(p_adam, torch.ones(4))
    assert len(opt.state) == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"lr": 0.0},
        {"lr": -0.01},
        {"adamw_lr": 0.0},
        {"momentum": -0.1},
        {"momentum": 1.0},
        {"ns_steps": 0},
    ],
)
def test_muon_rejects_invalid_hyperparameters(kwargs: dict[str, float | int]) -> None:
    """Muon raises ValueError on out-of-range learning rate, momentum, or ns_steps."""
    param = torch.nn.Parameter(torch.ones(2, 2))
    with pytest.raises(ValueError):
        Muon([{"params": [param], "use_muon": True}], **kwargs)  # type: ignore[arg-type]
