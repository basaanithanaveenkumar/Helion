"""ELR adaptive delta update gate with exact ``pi`` exit factor."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LAYERS


@LAYERS.register("adaptive_delta_update")
class AdaptiveDeltaUpdate(nn.Module):
    """Updates state via ``s_prev + (pi + exit_gate(cond)) * beta * (candidate - s_prev)``."""

    input_ports = (
        PortSpec("s_prev", ("B", "T", "D"), "floating"),
        PortSpec("candidate", ("B", "T", "D"), "floating"),
        PortSpec("s_tilde", ("B", "T", "D"), "floating"),
        PortSpec("cond", (1, 1, "C"), "floating"),
    )
    output_ports = (PortSpec("output", ("B", "T", "D"), "floating"),)

    model_dim: int
    d_cond: int

    def __init__(self, model_dim: int, d_cond: int = 256) -> None:
        """Initialize zero-init state gate, learnable gamma, and zero-init exit gate."""
        super().__init__()
        if model_dim <= 0:
            raise ValueError(f"model_dim must be positive, got {model_dim}.")
        if d_cond <= 0:
            raise ValueError(f"d_cond must be positive, got {d_cond}.")
        self.model_dim = model_dim
        self.d_cond = d_cond
        self.w_beta = nn.Linear(model_dim, model_dim, bias=True)
        self.gamma = nn.Parameter(torch.zeros(model_dim))
        self.exit_gate = nn.Linear(d_cond, model_dim, bias=False)
        # Zero-init both gate projections so updates follow the exact pi schedule at step 0.
        nn.init.zeros_(self.w_beta.weight)
        nn.init.zeros_(self.w_beta.bias)
        nn.init.zeros_(self.exit_gate.weight)

    def forward(
        self,
        s_prev: Tensor,
        candidate: Tensor,
        s_tilde: Tensor,
        cond: Tensor,
        loop_idx: int = 1,
    ) -> Tensor:
        """Apply adaptive delta transition with ``pi=1`` on loop 1 and ``pi=0`` for ``i >= 2``."""
        if s_prev.shape != candidate.shape or s_prev.shape != s_tilde.shape:
            raise ValueError(
                f"Shape mismatch: s_prev={s_prev.shape}, "
                f"candidate={candidate.shape}, s_tilde={s_tilde.shape}."
            )
        if loop_idx < 1:
            raise ValueError(f"loop_idx must be >= 1, got {loop_idx}.")
        # Step 1: compute state-dependent update rate beta scaled by softplus(gamma).
        beta_raw = torch.sigmoid(self.w_beta(s_tilde))  # (B, T, D)
        beta = beta_raw * F.softplus(self.gamma.to(dtype=beta_raw.dtype))  # (B, T, D)
        # Step 2: compute exact exit factor pi + exit_gate(cond).
        pi = 1.0 if loop_idx == 1 else 0.0
        exit_factor = pi + self.exit_gate(cond)  # (1, 1, D)
        # Step 3: blend previous state toward candidate while preserving residual dtype.
        delta = candidate - s_prev  # (B, T, D)
        out = s_prev + exit_factor * beta * delta  # (B, T, D)
        return out.to(dtype=s_prev.dtype)  # (B, T, D)
