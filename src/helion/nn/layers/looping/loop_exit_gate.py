"""Gated exit residual for recurrent-depth loops: s_i = s_{i-1} + beta * (r_i - s_{i-1})."""

import torch
import torch.nn as nn
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LAYERS


@LAYERS.register("loop_exit_gate")
class LoopExitGate(nn.Module):
    """Blends previous loop state and new pass output with a sigmoid gate (bias init ``-2.0``)."""

    input_ports = (
        PortSpec("state", ("B", "T", "D"), "floating"),
        PortSpec("candidate", ("B", "T", "D"), "floating"),
    )
    output_ports = (PortSpec("tokens", ("B", "T", "D"), "floating"),)

    def __init__(self, model_dim: int, bias_init: float = -2.0) -> None:
        """Initialize linear gate with bias ``bias_init`` (sigmoid(-2.0) ≈ 0.119)."""
        super().__init__()
        if model_dim <= 0:
            raise ValueError(f"model_dim must be positive, got {model_dim}.")
        self.model_dim = model_dim
        self.gate = nn.Linear(2 * model_dim, model_dim, bias=True)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, bias_init)

    def forward(self, state: Tensor, candidate: Tensor) -> Tensor:
        """Return ``state + sigmoid(W[state, candidate]) * (candidate - state)``."""
        if state.shape != candidate.shape:
            raise ValueError(f"Shape mismatch: state={state.shape}, candidate={candidate.shape}.")
        # Step 1: compute per-element update gate in (0, 1).
        combined = torch.cat([state, candidate], dim=-1)  # (B, T, 2D)
        beta = torch.sigmoid(self.gate(combined))  # (B, T, D)
        # Step 2: interpolate residually from previous state toward candidate.
        return state + beta * (candidate - state)  # (B, T, D)
