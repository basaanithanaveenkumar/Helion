"""Input-injection layer for recurrent/looped Transformer blocks."""

import torch
import torch.nn as nn
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LAYERS

_VALID_MODES = ("add", "linear", "gated")


@LAYERS.register("input_injection")
class InputInjection(nn.Module):
    """Combines recurrent state ``state`` with initial prelude representation ``input_state``."""

    input_ports = (
        PortSpec("state", ("B", "T", "D"), "floating"),
        PortSpec("input_state", ("B", "T", "D"), "floating"),
    )
    output_ports = (PortSpec("output", ("B", "T", "D"), "floating"),)

    def __init__(self, model_dim: int, mode: str = "add", use_bias: bool = False) -> None:
        """Build input-injection layer supporting ``add`` (default), ``linear``, and ``gated``."""
        super().__init__()
        if model_dim < 1:
            raise ValueError(f"model_dim must be >= 1, got {model_dim}.")
        if mode not in _VALID_MODES:
            raise ValueError(f"mode must be one of {_VALID_MODES}, got {mode!r}.")
        self.model_dim = model_dim
        self.mode = mode
        # Only linear and gated modes allocate a projection from [state, input_state] -> D.
        self.projection: nn.Linear | None = (
            nn.Linear(model_dim * 2, model_dim, bias=use_bias)
            if mode in ("linear", "gated")
            else None
        )

    def forward(self, state: Tensor, input_state: Tensor) -> Tensor:
        """Mix recurrent ``state`` with ``input_state``; both have shape ``(B, T, D)``."""
        # Step 1: default parameter-free residual addition.
        if self.mode == "add":
            return state + input_state  # (B, T, D) element-wise sum
        # Step 2: concatenate recurrent state and prelude anchor along the feature axis.
        combined = torch.cat([state, input_state], dim=-1)  # (B, T, 2D)
        assert self.projection is not None
        projected = self.projection(combined)  # (B, T, D) linear projection
        if self.mode == "linear":
            return projected  # (B, T, D) Huginn / Recurrent-Depth style adapter
        # Step 3: gated interpolation between recurrent state and input anchor.
        gate = torch.sigmoid(projected)  # (B, T, D) values in (0, 1)
        left = gate * state  # (B, T, D) keep fraction of recurrent state
        right = (1.0 - gate) * input_state  # (B, T, D) inject complement of anchor
        return left + right  # (B, T, D)
