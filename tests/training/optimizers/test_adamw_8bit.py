"""Unit tests for pure-PyTorch blockwise 8-bit AdamW optimizer."""

import pytest
import torch

from helion.training.optimizers.adamw_8bit import AdamW8Bit


def test_adamw_8bit_state_dtypes() -> None:
    """m_q and v_q are stored as int8; m_scale and v_scale as float32."""
    torch.manual_seed(0)
    param = torch.nn.Parameter(torch.randn(16, 8, dtype=torch.float32))
    opt = AdamW8Bit([param], lr=1e-2, block_size=32)

    loss = (param**2).sum()
    loss.backward()
    opt.step()

    state = opt.state[param]
    assert state["m_q"].dtype == torch.int8
    assert state["v_q"].dtype == torch.uint8
    assert state["m_scale"].dtype == torch.float32
    assert state["v_scale"].dtype == torch.float32
    assert state["m_q"].shape == param.shape
    assert state["v_q"].shape == param.shape
    assert state["m_scale"].numel() == 4
    assert "comp" not in state


def test_adamw_8bit_reduces_quadratic_loss_fp32() -> None:
    """Optimization steps reduce a simple quadratic loss in float32."""
    torch.manual_seed(42)
    target = torch.randn(8, 8, dtype=torch.float32)
    param = torch.nn.Parameter(torch.zeros_like(target))
    opt = AdamW8Bit([param], lr=5e-2, weight_decay=0.0, block_size=16)

    initial_loss = ((param - target) ** 2).mean().item()
    for _ in range(40):
        opt.zero_grad()
        loss = ((param - target) ** 2).mean()
        loss.backward()
        opt.step()
    final_loss = ((param - target) ** 2).mean().item()

    assert final_loss < initial_loss * 0.1


def test_adamw_8bit_kahan_bf16_accumulates_tiny_updates() -> None:
    """use_kahan=True creates comp buffer and avoids bf16 rounding stagnation."""
    p_kahan = torch.nn.Parameter(torch.ones(8, dtype=torch.bfloat16))
    p_plain = torch.nn.Parameter(torch.ones(8, dtype=torch.bfloat16))

    opt_kahan = AdamW8Bit([p_kahan], lr=1e-3, weight_decay=0.0, block_size=8, use_kahan=True)
    opt_plain = AdamW8Bit([p_plain], lr=1e-3, weight_decay=0.0, block_size=8, use_kahan=False)

    for _ in range(20):
        p_kahan.grad = torch.ones_like(p_kahan)
        p_plain.grad = torch.ones_like(p_plain)
        opt_kahan.step()
        opt_plain.step()

    state = opt_kahan.state[p_kahan]
    assert "comp" in state
    assert state["comp"].shape == p_kahan.shape
    assert torch.all(p_kahan.float() < 1.0)
    assert torch.all(p_plain.float() == 1.0)


def test_adamw_8bit_state_dict_round_trip_preserves_dtypes() -> None:
    """state_dict() / load_state_dict() preserves int8 moments and float32 scales."""
    torch.manual_seed(7)
    p1 = torch.nn.Parameter(torch.randn(10, 6, dtype=torch.float32))
    opt1 = AdamW8Bit([p1], lr=1e-2, block_size=16)
    (p1**2).sum().backward()
    opt1.step()

    saved = opt1.state_dict()

    p2 = torch.nn.Parameter(p1.detach().clone())
    opt2 = AdamW8Bit([p2], lr=1e-2, block_size=16)
    opt2.load_state_dict(saved)

    s1 = opt1.state[p1]
    s2 = opt2.state[p2]
    assert s2["m_q"].dtype == torch.int8
    assert s2["v_q"].dtype == torch.uint8
    assert s2["m_scale"].dtype == torch.float32
    assert s2["v_scale"].dtype == torch.float32
    assert torch.equal(s2["m_q"], s1["m_q"])
    assert torch.equal(s2["v_q"], s1["v_q"])
    assert torch.equal(s2["m_scale"], s1["m_scale"])
    assert torch.equal(s2["v_scale"], s1["v_scale"])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"lr": 0.0},
        {"lr": -1e-3},
        {"eps": 0.0},
        {"eps": -1e-8},
        {"weight_decay": -0.01},
        {"block_size": 0},
        {"betas": (-0.1, 0.95)},
        {"betas": (1.0, 0.95)},
        {"betas": (0.9, 1.0)},
    ],
)
def test_adamw_8bit_invalid_hyperparameters(kwargs: dict[str, object]) -> None:
    """Invalid optimizer arguments raise ValueError."""
    param = torch.nn.Parameter(torch.ones(4))
    with pytest.raises(ValueError):
        AdamW8Bit([param], **kwargs)  # type: ignore[arg-type]
