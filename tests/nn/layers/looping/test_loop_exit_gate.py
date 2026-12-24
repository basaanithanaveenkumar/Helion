"""Unit tests for LoopExitGate residual interpolation."""

import math

import pytest
import torch

from helion.core.registry import LAYERS
from helion.nn.layers.looping.loop_exit_gate import LoopExitGate


def test_loop_exit_gate_bias_init_and_interpolation() -> None:
    """At init (bias=-2.0), output equals state + sigmoid(-2.0) * (candidate - state)."""
    assert LAYERS.get("loop_exit_gate") is LoopExitGate
    gate = LoopExitGate(model_dim=8, bias_init=-2.0)
    state = torch.randn(2, 4, 8)
    cand = torch.randn(2, 4, 8)
    out = gate(state, cand)
    beta = 1.0 / (1.0 + math.exp(2.0))
    expected = state + beta * (cand - state)
    torch.testing.assert_close(out, expected, atol=1e-6, rtol=1e-6)
    with pytest.raises(ValueError):
        gate(state, torch.randn(2, 4, 16))
