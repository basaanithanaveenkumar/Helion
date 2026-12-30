"""Unit tests for LayerLoopRunner (Loopie, arXiv:2607.16051)."""

import pytest
import torch
import torch.nn as nn

from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.core.nodes.layer_loop_runner import LayerLoopRunner
from helion.core.ports.port_spec import PortSpec


class _DummyMoELayer(nn.Module):
    """Minimal layer returning primary ``tokens`` and scalar ``aux_loss``."""

    input_ports = (PortSpec("tokens", ("B", "T", "D"), "floating"),)
    output_ports = (
        PortSpec("tokens", ("B", "T", "D"), "floating"),
        PortSpec("aux_loss", (), "floating"),
    )

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(
        self, tokens: torch.Tensor, cond: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        del cond
        out = self.proj(tokens)
        return {"tokens": out, "aux_loss": out.pow(2).mean()}


def test_layer_loop_zero_init_preserves_one_loop_exact() -> None:
    """At step 0 (zero-init heads), k=1 and k=4 produce identical outputs."""
    torch.manual_seed(42)
    layer = _DummyMoELayer(16)
    runner = LayerLoopRunner(layer, model_dim=16, num_loops=2, max_loops=4, d_cond=8, low_rank=4)
    x = torch.randn(2, 5, 16)
    with torch.no_grad():
        out_k1 = runner(x, num_loops=1)
        out_k4 = runner(x, num_loops=4)
    torch.testing.assert_close(out_k1["tokens"], out_k4["tokens"], atol=1e-6, rtol=1e-6)
    assert "aux_loss" in out_k4 and out_k4["aux_loss"].ndim == 0


def test_layer_loop_diverges_when_exit_gate_nonzero() -> None:
    """Once exit_gate moves off zero, looping k=4 changes the state relative to k=1."""
    torch.manual_seed(7)
    layer = _DummyMoELayer(16)
    runner = LayerLoopRunner(layer, model_dim=16, num_loops=2, max_loops=4, d_cond=8, low_rank=4)
    with torch.no_grad():
        runner.adaptive_delta.exit_gate.weight.normal_(std=0.2)
    x = torch.randn(2, 5, 16)
    with torch.no_grad():
        out_k1 = runner(x, num_loops=1)["tokens"]
        out_k4 = runner(x, num_loops=4)["tokens"]
    assert not torch.allclose(out_k1, out_k4)


def test_layer_loop_backward_and_validation() -> None:
    """Backward passes cleanly through all k loops and invalid configs raise clearly."""
    layer = _DummyMoELayer(16)
    runner = LayerLoopRunner(layer, model_dim=16, num_loops=2, max_loops=4, d_cond=8, low_rank=4)
    x = torch.randn(2, 4, 16, requires_grad=True)
    out = runner(x, num_loops=3)
    loss = out["tokens"].mean() + out["aux_loss"]
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    with pytest.raises(ValueError):
        runner(x, num_loops=5)
    with pytest.raises(ConfigSchemaError):
        LayerLoopRunner.validate_config({"loop_mode": "layer_loop", "max_loops": 1}, 2, "core.l0")
    with pytest.raises(ConfigSchemaError):
        LayerLoopRunner.validate_config({"loop_mode": "layer_loop"}, None, "core.l0")
