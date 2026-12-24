"""Huginn-style concat-projection input injection for recurrent-depth models."""

import torch
import torch.nn as nn
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LAYERS


@LAYERS.register("concat_projection")
class ConcatProjection(nn.Module):
    """Projects concatenated ``[state, input]`` from ``2D`` back to ``D``."""

    input_ports = (
        PortSpec("state", ("B", "T", "D"), "floating"),
        PortSpec("input", ("B", "T", "D"), "floating"),
    )
    output_ports = (PortSpec("tokens", ("B", "T", "D"), "floating"),)

    def __init__(self, model_dim: int, bias: bool = False) -> None:
        """Create linear projection ``(2 * model_dim) -> model_dim``."""
        super().__init__()
        if model_dim < 1:
            raise ValueError(f"model_dim must be >= 1, got {model_dim}.")
        self.model_dim = model_dim
        self.projection = nn.Linear(model_dim * 2, model_dim, bias=bias)

    def forward(self, state: Tensor, input: Tensor) -> Tensor:  # noqa: A002
        """Combine ``state`` and fixed ``input`` of shape ``(B, T, D)`` into ``(B, T, D)``."""
        # Step 1: concatenate recurrent state and fixed input along feature dim.
        combined = torch.cat([state, input], dim=-1)  # (B, T, 2D)
        # Step 2: project back to model_dim.
        return self.projection(combined)  # (B, T, D)
