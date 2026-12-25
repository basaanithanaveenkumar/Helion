"""Unit tests for pure-PyTorch blockwise 8-bit Muon optimizer."""

import pytest
import torch
import torch.nn as nn

from helion.training.optimizers.muon_8bit import Muon8Bit


def test_muon_8bit_state_dtypes_muon_and_adamw_groups() -> None:
    """Muon 2D params use int8 buf_q + fp32 buf_scale; non-Muon use int8 m_q/v_q + fp32 scales."""
    torch.manual_seed(0)
    w_muon = nn.Parameter(torch.randn(16, 8, dtype=torch.float32))
    b_adamw = nn.Parameter(torch.randn(16, dtype=torch.float32))
    opt = Muon8Bit(
        [
            {"params": [w_muon], "use_muon": True, "lr": 0.02},
            {"params": [b_adamw], "use_muon": False, "lr": 1e-3},
        ],
        block_size=32,
    )

    loss = (w_muon**2).sum() + (b_adamw**2).sum()
    loss.backward()
    opt.step()

    muon_state = opt.state[w_muon]
    assert muon_state["buf_q"].dtype == torch.int8
    assert muon_state["buf_scale"].dtype == torch.float32
    assert muon_state["buf_q"].shape == w_muon.shape
    assert muon_state["buf_scale"].numel() == 4
    assert "comp" not in muon_state

    adamw_state = opt.state[b_adamw]
    assert adamw_state["m_q"].dtype == torch.int8
    assert adamw_state["v_q"].dtype == torch.uint8
    assert adamw_state["m_scale"].dtype == torch.float32
    assert adamw_state["v_scale"].dtype == torch.float32
    assert adamw_state["m_q"].shape == b_adamw.shape
    assert adamw_state["v_q"].shape == b_adamw.shape
    assert adamw_state["m_scale"].numel() == 1
    assert "comp" not in adamw_state


def test_muon_8bit_reduces_loss_on_tiny_mixed_model() -> None:
    """Optimization reduces loss on a tiny model with 2D hidden weights and 1D bias/norm params."""
    torch.manual_seed(42)
    layer1 = nn.Linear(8, 8, bias=True)
    norm = nn.LayerNorm(8)
    layer2 = nn.Linear(8, 4, bias=True)
    model = nn.Sequential(layer1, norm, layer2)

    x = torch.randn(16, 8)
    target = torch.randn(16, 4)

    muon_params = [layer1.weight, layer2.weight]
    adamw_params = [layer1.bias, layer2.bias, norm.weight, norm.bias]
    opt = Muon8Bit(
        [
            {"params": muon_params, "use_muon": True, "lr": 0.05, "weight_decay": 0.0},
            {"params": adamw_params, "use_muon": False, "lr": 2e-2, "weight_decay": 0.0},
        ],
        block_size=16,
    )

    with torch.no_grad():
        initial_loss = ((model(x) - target) ** 2).mean().item()

    for _ in range(30):
        opt.zero_grad()
        loss = ((model(x) - target) ** 2).mean()
        loss.backward()
        opt.step()

    with torch.no_grad():
        final_loss = ((model(x) - target) ** 2).mean().item()

    assert final_loss < initial_loss * 0.25


def test_muon_8bit_kahan_bf16_and_state_dict_preserves_fp32_scales() -> None:
    """use_kahan=True on bf16 creates comp buffer and load_state_dict keeps exact fp32 scales."""
    torch.manual_seed(7)
    w1 = nn.Parameter(torch.randn(8, 8, dtype=torch.bfloat16))
    b1 = nn.Parameter(torch.randn(8, dtype=torch.bfloat16))
    opt1 = Muon8Bit(
        [
            {"params": [w1], "use_muon": True, "lr": 0.01},
            {"params": [b1], "use_muon": False, "lr": 1e-3},
        ],
        block_size=16,
        use_kahan=True,
    )

    w1.grad = torch.randn_like(w1) * 0.137
    b1.grad = torch.randn_like(b1) * 0.273
    opt1.step()

    s1_w = opt1.state[w1]
    s1_b = opt1.state[b1]
    assert "comp" in s1_w and s1_w["comp"].shape == w1.shape
    assert "comp" in s1_b and s1_b["comp"].shape == b1.shape

    # Inject a high-precision fp32 scale that would lose precision if cast to bfloat16.
    precise_scale = torch.full_like(s1_w["buf_scale"], 1.23456789, dtype=torch.float32)
    s1_w["buf_scale"] = precise_scale.clone()
    precise_m_scale = torch.full_like(s1_b["m_scale"], 0.98765432, dtype=torch.float32)
    s1_b["m_scale"] = precise_m_scale.clone()

    saved = opt1.state_dict()

    w2 = nn.Parameter(w1.detach().clone())
    b2 = nn.Parameter(b1.detach().clone())
    opt2 = Muon8Bit(
        [
            {"params": [w2], "use_muon": True, "lr": 0.01},
            {"params": [b2], "use_muon": False, "lr": 1e-3},
        ],
        block_size=16,
        use_kahan=True,
    )
    opt2.load_state_dict(saved)

    s2_w = opt2.state[w2]
    s2_b = opt2.state[b2]
    assert s2_w["buf_q"].dtype == torch.int8
    assert s2_w["buf_scale"].dtype == torch.float32
    assert torch.equal(s2_w["buf_scale"], precise_scale)
    assert not torch.equal(s2_w["buf_scale"], precise_scale.to(torch.bfloat16).float())

    assert s2_b["m_q"].dtype == torch.int8
    assert s2_b["v_q"].dtype == torch.uint8
    assert s2_b["m_scale"].dtype == torch.float32
    assert s2_b["v_scale"].dtype == torch.float32
    assert torch.equal(s2_b["m_scale"], precise_m_scale)
    assert not torch.equal(s2_b["m_scale"], precise_m_scale.to(torch.bfloat16).float())


@pytest.mark.parametrize(
    "kwargs",
    [
        {"lr": 0.0},
        {"lr": -0.01},
        {"adamw_lr": 0.0},
        {"adamw_lr": -1e-4},
        {"momentum": -0.1},
        {"momentum": 1.0},
        {"ns_steps": 0},
        {"block_size": 0},
        {"eps": 0.0},
        {"weight_decay": -0.01},
        {"adamw_betas": (-0.1, 0.95)},
        {"adamw_betas": (1.0, 0.95)},
        {"adamw_betas": (0.9, 1.0)},
    ],
)
def test_muon_8bit_invalid_hyperparameters(kwargs: dict[str, object]) -> None:
    """Invalid optimizer arguments raise ValueError."""
    param = nn.Parameter(torch.ones(4, 4))
    with pytest.raises(ValueError):
        Muon8Bit([param], **kwargs)  # type: ignore[arg-type]
