"""SwiGLU gated feed-forward layer."""

import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LAYERS


@LAYERS.register("swiglu")
class SwiGLU(nn.Module):
    """Gated linear unit with SiLU activation: ``down(silu(gate(x)) * up(x))``."""

    input_ports = (PortSpec("tokens", ("...", "D"), "floating"),)
    output_ports = (PortSpec("output", ("...", "D"), "floating"),)

    model_dim: int
    hidden_dim: int

    def __init__(self, model_dim: int, hidden_dim: int, use_bias: bool = False) -> None:
        """Validate positive dimensions and create gate, up, and down projections."""
        super().__init__()
        if model_dim <= 0:
            raise ValueError(f"model_dim must be positive, got {model_dim}.")
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {hidden_dim}.")
        self.model_dim = model_dim
        self.hidden_dim = hidden_dim
        self.gate = nn.Linear(model_dim, hidden_dim, bias=use_bias)
        self.up = nn.Linear(model_dim, hidden_dim, bias=use_bias)
        self.down = nn.Linear(hidden_dim, model_dim, bias=use_bias)

    def forward(self, tokens: Tensor) -> Tensor:
        """Apply SwiGLU transformation preserving shape ``(..., model_dim)``."""
        if tokens.shape[-1] != self.model_dim:
            raise ValueError(
                f"Expected last dim == {self.model_dim}, got {tokens.shape[-1]}."
            )
        # Step 1: gated linear unit with SiLU activation.
        g = self.gate(tokens)  # (..., hidden_dim) linear
        g = F.silu(g)  # (..., hidden_dim) activation: g * sigmoid(g)
        u = self.up(tokens)  # (..., hidden_dim) linear, no activation
        h = g * u  # (..., hidden_dim) gating: element-wise multiply
        # Step 2: project back to model_dim.
        return self.down(h)  # (..., model_dim) linear
