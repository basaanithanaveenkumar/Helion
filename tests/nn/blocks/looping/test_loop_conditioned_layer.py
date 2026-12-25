"""Unit tests for LoopConditionedLayer."""

from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from helion.core.registry import BLOCKS
from helion.nn.blocks.looping.loop_conditioned_layer import LoopConditionedLayer


class _DictOperator(nn.Module):
    """Minimal operator returning a dict with output, aux_loss, and diagnostics."""

    def __init__(self, model_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(model_dim, model_dim, bias=False)

    def forward(self, tokens: Tensor, attention_mask: Tensor | None = None) -> dict[str, Any]:
        del attention_mask
        out = self.proj(tokens)
        return {
            "output": out,
            "seq_aux_loss": out.pow(2).mean(),
            "act_rms": out.detach().pow(2).mean().sqrt(),
        }


def test_loop_conditioned_layer_registered() -> None:
    """LoopConditionedLayer is registered in BLOCKS under 'loop_conditioned_layer'."""
    assert "loop_conditioned_layer" in BLOCKS
    assert BLOCKS.get("loop_conditioned_layer") is LoopConditionedLayer


def test_loop_conditioned_layer_zero_init_residual_and_diagnostics() -> None:
    """At zero-init, output equals tokens + operator(norm(tokens)) and preserves dict metadata."""
    torch.manual_seed(0)
    op = _DictOperator(model_dim=16)
    layer = LoopConditionedLayer(operator=op, model_dim=16, d_cond=8, low_rank=4)

    tokens = torch.randn(2, 4, 16)
    cond = torch.randn(1, 1, 8)
    out = layer(tokens, cond)

    expected = tokens + op(layer.norm(tokens))["output"]
    assert torch.allclose(out["output"], expected, atol=1e-6)
    assert "seq_aux_loss" in out
    assert "act_rms" in out


def test_loop_conditioned_layer_backward() -> None:
    """Backward pass propagates gradients through tokens, cond, adapter, and operator."""
    torch.manual_seed(0)
    op = _DictOperator(model_dim=16)
    layer = LoopConditionedLayer(operator=op, model_dim=16, d_cond=8, low_rank=4)
    with torch.no_grad():
        layer.cond_proj.weight.normal_(0.0, 0.2)
        layer.low_rank_up.weight.normal_(0.0, 0.2)

    tokens = torch.randn(2, 4, 16, requires_grad=True)
    cond = torch.randn(1, 1, 8, requires_grad=True)
    out = layer(tokens, cond)
    loss = out["output"].sum() + out["seq_aux_loss"]
    loss.backward()

    assert tokens.grad is not None and tokens.grad.abs().sum() > 0
    assert cond.grad is not None and cond.grad.abs().sum() > 0
    assert op.proj.weight.grad is not None and op.proj.weight.grad.abs().sum() > 0
    assert layer.cond_proj.weight.grad is not None
    assert layer.low_rank_up.weight.grad is not None
