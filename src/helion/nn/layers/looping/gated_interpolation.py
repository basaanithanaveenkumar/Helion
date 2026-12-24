"""Gated-interpolation input injection for recurrent-depth models."""

import torch
import torch.nn as nn
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LAYERS


@LAYERS.register("gated_interpolation")
class GatedInterpolation(nn.Module):
    """Learns element-wise gate ``g in [0, 1]`` for ``g * state + (1 - g) * input``."""

    input_ports = (
        PortSpec("state", ("B", "T", "D"), "floating"),
        PortSpec("input", ("B", "T", "D"), "floating"),
    )
    output_ports = (PortSpec("tokens", ("B", "T", "D"), "floating"),)

    def __init__(self, model_dim: int, bias: bool = False) -> None:
        """Create linear gate projection ``(2 * model_dim) -> model_dim``."""
        super().__init__()
        if model_dim < 1:
            raise ValueError(f"model_dim must be >= 1, got {model_dim}.")
        self.model_dim = model_dim
        self.gate_proj = nn.Linear(model_dim * 2, model_dim, bias=bias)

    def forward(self, state: Tensor, input: Tensor) -> Tensor:  # noqa: A002
        """Interpolate ``state`` and fixed ``input`` with learned sigmoid gate."""
        # Step 1: compute per-element gate in (0, 1) from [state, input].
        combined = torch.cat([state, input], dim=-1)  # (B, T, 2D)
        gate = torch.sigmoid(self.gate_proj(combined))  # (B, T, D) values in [0, 1]
        # Step 2: interpolate between recurrent state and fixed input.
        left = gate * state  # (B, T, D)
        right = (1.0 - gate) * input  # (B, T, D)
        return left + right  # (B, T, D)
