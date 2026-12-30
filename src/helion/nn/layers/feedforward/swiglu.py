"""SwiGLU gated feed-forward layer."""

import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LAYERS
from helion.nn.layers.feedforward.fused_silu_mul import fused_silu_mul


@LAYERS.register("swiglu")
class SwiGLU(nn.Module):
    """Gated linear unit with SiLU activation: ``down(silu(gate(x)) * up(x))``."""

    input_ports = (PortSpec("tokens", ("...", "D"), "floating"),)
    output_ports = (PortSpec("output", ("...", "D"), "floating"),)

    model_dim: int
    hidden_dim: int
    dropout: float
    use_fused_projections: bool

    def __init__(
        self,
        model_dim: int,
        hidden_dim: int,
        use_bias: bool = False,
        dropout: float = 0.0,
        use_fused_projections: bool = False,
    ) -> None:
        """Validate positive dimensions and create SwiGLU projections and dropout."""
        super().__init__()
        if model_dim <= 0:
            raise ValueError(f"model_dim must be positive, got {model_dim}.")
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {hidden_dim}.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}.")
        self.model_dim = model_dim
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.use_fused_projections = use_fused_projections
        if use_fused_projections:
            # Fuse gate and up into one GEMM [D -> 2*H] to cut kernel launches and HBM traffic.
            self.gate_up = nn.Linear(model_dim, 2 * hidden_dim, bias=use_bias)
        else:
            self.gate = nn.Linear(model_dim, hidden_dim, bias=use_bias)
            self.up = nn.Linear(model_dim, hidden_dim, bias=use_bias)
        self.down = nn.Linear(hidden_dim, model_dim, bias=use_bias)
        self.drop = nn.Dropout(dropout)

    def forward(self, tokens: Tensor) -> Tensor:
        """Apply SwiGLU transformation preserving shape ``(..., model_dim)``."""
        if tokens.shape[-1] != self.model_dim:
            raise ValueError(
                f"Expected last dim == {self.model_dim}, got {tokens.shape[-1]}."
            )
        # Step 1: gated linear unit with SiLU activation (fused or separate GEMMs).
        if self.use_fused_projections:
            gu = self.gate_up(tokens)  # (..., 2*hidden_dim) fused linear
            h = fused_silu_mul(gu)  # (..., hidden_dim) fused silu(g) * u
        else:
            g = self.gate(tokens)  # (..., hidden_dim) linear
            g = F.silu(g)  # (..., hidden_dim) activation: g * sigmoid(g)
            u = self.up(tokens)  # (..., hidden_dim) linear, no activation
            h = g * u  # (..., hidden_dim) gating: element-wise multiply
        # Step 2: project back to model_dim and apply dropout.
        out = self.down(h)  # (..., model_dim) linear
        return self.drop(out)  # (..., model_dim) dropout (no-op when p=0)
