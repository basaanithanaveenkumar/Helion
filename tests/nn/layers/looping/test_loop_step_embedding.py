"""Unit tests for LoopStepEmbedding per-iteration learned embedding layer."""

import pytest
import torch

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LAYERS
from helion.nn.layers.looping.loop_step_embedding import LoopStepEmbedding


def test_loop_step_embedding_registry_and_ports() -> None:
    """LoopStepEmbedding is registered in LAYERS as 'loop_step_embedding' and declares ports."""
    assert "loop_step_embedding" in LAYERS
    assert LAYERS.get("loop_step_embedding") is LoopStepEmbedding
    layer = LAYERS.build({"type": "loop_step_embedding", "max_loops": 4, "model_dim": 8})
    assert isinstance(layer, LoopStepEmbedding)
    assert layer.input_ports == (PortSpec("tokens", ("B", "T", "D"), "floating"),)
    assert layer.output_ports == (PortSpec("output", ("B", "T", "D"), "floating"),)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_zero_initialized_identity_forward_across_steps(dtype: torch.dtype) -> None:
    """At initialization weights are all zero so forward(tokens, idx) equals tokens identically."""
    torch.manual_seed(721)
    layer = LoopStepEmbedding(max_loops=4, model_dim=6)
    assert torch.count_nonzero(layer.embedding.weight).item() == 0

    tokens = torch.randn(2, 5, 6, dtype=dtype)
    for step_idx in range(4):
        out = layer(tokens, step_idx)
        assert out.dtype == dtype
        assert torch.equal(out, tokens)


def test_distinct_step_weights_shift_tokens_and_route_gradients() -> None:
    """Modifying step 0 vs step 1 weights produces distinct broadcast shifts and targeted grads."""
    layer = LoopStepEmbedding(max_loops=3, model_dim=4)
    vec_0 = torch.tensor([1.0, -2.0, 0.5, 3.0])
    vec_1 = torch.tensor([-0.5, 0.25, 4.0, -1.5])
    with torch.no_grad():
        layer.embedding.weight[0].copy_(vec_0)
        layer.embedding.weight[1].copy_(vec_1)

    tokens = torch.ones(2, 3, 4, dtype=torch.float32, requires_grad=True)
    out_0 = layer(tokens, loop_index=0)
    out_1 = layer(tokens, loop_index=1)

    # Exact fp32 broadcast addition matches within 1e-6.
    torch.testing.assert_close(out_0, tokens + vec_0.view(1, 1, 4), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(out_1, tokens + vec_1.view(1, 1, 4), atol=1e-6, rtol=1e-6)
    assert not torch.allclose(out_0, out_1)

    out_1.sum().backward()
    assert tokens.grad is not None and torch.equal(tokens.grad, torch.ones_like(tokens))
    assert layer.embedding.weight.grad is not None
    # Only loop_index=1 was backpropagated (summed over B*T = 6 positions).
    torch.testing.assert_close(
        layer.embedding.weight.grad[1], torch.full((4,), 6.0), atol=1e-6, rtol=1e-6
    )
    assert torch.count_nonzero(layer.embedding.weight.grad[0]).item() == 0
    assert torch.count_nonzero(layer.embedding.weight.grad[2]).item() == 0


@pytest.mark.parametrize("bad_loop_idx", [-1, -3, 4, 7])
def test_out_of_range_loop_index_and_invalid_init_raise_value_error(bad_loop_idx: int) -> None:
    """Out-of-range loop_index or non-positive max_loops/model_dim raises ValueError."""
    layer = LoopStepEmbedding(max_loops=4, model_dim=6)
    tokens = torch.zeros(1, 2, 6)
    with pytest.raises(ValueError, match="loop_index"):
        layer(tokens, bad_loop_idx)

    with pytest.raises(ValueError, match="max_loops"):
        LoopStepEmbedding(max_loops=0, model_dim=6)
    with pytest.raises(ValueError, match="model_dim"):
        LoopStepEmbedding(max_loops=4, model_dim=0)
