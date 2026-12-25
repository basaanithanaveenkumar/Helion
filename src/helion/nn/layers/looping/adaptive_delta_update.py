"""Dory 2.0 adaptive delta update gate for recurrent-depth loop transitions."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LAYERS


@LAYERS.register("adaptive_delta_update")
class AdaptiveDeltaUpdate(nn.Module):
    """Updates state via ``s_prev + beta_hat * (candidate - s_prev)`` with conditioned exit gate."""

    input_ports = (
        PortSpec("s_prev", ("B", "T", "D"), "floating"),
        PortSpec("s_tilde", ("B", "T", "D"), "floating"),
        PortSpec("candidate", ("B", "T", "D"), "floating"),
        PortSpec("cond", (1, 1, "C"), "floating"),
    )
    output_ports = (PortSpec("output", ("B", "T", "D"), "floating"),)

    model_dim: int
    d_cond: int

    def __init__(self, model_dim: int, d_cond: int = 128) -> None:
        """Initialize state gate projection, learnable gamma scale, and exit gate projection."""
        super().__init__()
        if model_dim <= 0:
            raise ValueError(f"model_dim must be positive, got {model_dim}.")
        if d_cond <= 0:
            raise ValueError(f"d_cond must be positive, got {d_cond}.")
        self.model_dim = model_dim
        self.d_cond = d_cond
        self.w_beta = nn.Linear(model_dim, model_dim, bias=True)
        self.gamma = nn.Parameter(torch.zeros(model_dim))
        self.exit_gate_proj = nn.Linear(d_cond, model_dim, bias=True)

    def forward(
        self,
        s_prev: Tensor,
        s_tilde: Tensor,
        candidate: Tensor,
        cond: Tensor,
    ) -> Tensor:
        """Blend ``s_prev`` toward ``candidate`` using state- and loop-conditioned step size."""
        if s_prev.shape != s_tilde.shape or s_prev.shape != candidate.shape:
            raise ValueError(
                f"Shape mismatch: s_prev={s_prev.shape}, "
                f"s_tilde={s_tilde.shape}, candidate={candidate.shape}."
            )
        # Step 1: compute state-dependent update rate scaled by softplus(gamma).
        beta_raw = torch.sigmoid(self.w_beta(s_tilde))  # (B, T, D)
        beta = beta_raw * F.softplus(self.gamma)  # (B, T, D)
        # Step 2: compute loop-conditioned exit scale and combine.
        exit_scale = torch.sigmoid(self.exit_gate_proj(cond))  # (1, 1, D)
        beta_hat = beta * exit_scale  # (B, T, D)
        # Step 3: apply adaptive delta residual update.
        delta = candidate - s_prev  # (B, T, D)
        return s_prev + beta_hat * delta  # (B, T, D)
