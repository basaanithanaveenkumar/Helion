"""Unit tests for LoopConditioner."""

import pytest
import torch

from helion.core.registry import LAYERS
from helion.nn.layers.looping.loop_conditioner import LoopConditioner


def test_loop_conditioner_registered() -> None:
    """LoopConditioner is registered in LAYERS under 'loop_conditioner'."""
    assert "loop_conditioner" in LAYERS
    assert LAYERS.get("loop_conditioner") is LoopConditioner


def test_loop_conditioner_zero_init_output() -> None:
    """Zero-initialized output projection produces exact zeros of shape (1, 1, d_cond)."""
    cond_mlp = LoopConditioner(d_cond=16, max_loops=4)
    out = cond_mlp(loop_idx=2, total_loops=4, device=torch.device("cpu"), dtype=torch.float32)
    assert out.shape == (1, 1, 16)
    assert torch.all(out == 0.0)


def test_loop_conditioner_different_outputs_after_setting_weights() -> None:
    """Non-zero weights produce distinct conditioning vectors for different loop indices/budgets."""
    torch.manual_seed(0)
    cond_mlp = LoopConditioner(d_cond=16, max_loops=4)
    with torch.no_grad():
        cond_mlp.fc2.weight.normal_(0.0, 0.5)
        cond_mlp.fc2.bias.zero_()
    out_1_of_2 = cond_mlp(1, 2, torch.device("cpu"), torch.float32)
    out_2_of_2 = cond_mlp(2, 2, torch.device("cpu"), torch.float32)
    out_2_of_4 = cond_mlp(2, 4, torch.device("cpu"), torch.float32)
    assert not torch.allclose(out_1_of_2, out_2_of_2)
    assert not torch.allclose(out_2_of_2, out_2_of_4)


def test_loop_conditioner_invalid_args_raise() -> None:
    """Invalid constructor or forward arguments raise ValueError."""
    with pytest.raises(ValueError, match="d_cond"):
        LoopConditioner(d_cond=0, max_loops=4)
    with pytest.raises(ValueError, match="max_loops"):
        LoopConditioner(d_cond=16, max_loops=0)

    cond_mlp = LoopConditioner(d_cond=16, max_loops=4)
    with pytest.raises(ValueError, match="loop_idx"):
        cond_mlp(0, 2, torch.device("cpu"), torch.float32)
    with pytest.raises(ValueError, match="loop_idx"):
        cond_mlp(3, 2, torch.device("cpu"), torch.float32)
    with pytest.raises(ValueError, match="loop_idx"):
        cond_mlp(1, 5, torch.device("cpu"), torch.float32)
