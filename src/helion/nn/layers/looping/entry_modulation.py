"""Dory 2.0 loop-entry modulation blending normalized recurrent state with input anchor."""

import torch.nn as nn
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LAYERS
from helion.nn.layers.normalization.rms_norm import RMSNorm


@LAYERS.register("entry_modulation")
class EntryModulation(nn.Module):
    """Applies conditioned RMSNorm scaling and input re-injection for loops ``i >= 2``."""

    input_ports = (
        PortSpec("s_tilde", ("B", "T", "D"), "floating"),
        PortSpec("h_in", ("B", "T", "D"), "floating"),
        PortSpec("cond", (1, 1, "C"), "floating"),
    )
    output_ports = (PortSpec("output", ("B", "T", "D"), "floating"),)

    model_dim: int
    d_cond: int

    def __init__(self, model_dim: int, d_cond: int = 128, eps: float = 1e-6) -> None:
        """Initialize RMSNorm and zero-initialized conditioning projection."""
        super().__init__()
        if model_dim <= 0:
            raise ValueError(f"model_dim must be positive, got {model_dim}.")
        if d_cond <= 0:
            raise ValueError(f"d_cond must be positive, got {d_cond}.")
        self.model_dim = model_dim
        self.d_cond = d_cond
        self.norm = RMSNorm(model_dim, eps=eps)
        self.cond_proj = nn.Linear(d_cond, 2 * model_dim, bias=True)
        # Zero-init so loop entry starts as pure RMSNorm(s_tilde) at step 0.
        nn.init.zeros_(self.cond_proj.weight)
        nn.init.zeros_(self.cond_proj.bias)

    def forward(
        self,
        s_tilde: Tensor,
        h_in: Tensor,
        cond: Tensor,
        loop_idx: int = 2,
    ) -> Tensor:
        """Pass ``s_tilde`` unchanged on loop 1; modulate/re-inject ``h_in`` for ``i >= 2``."""
        if s_tilde.shape != h_in.shape:
            raise ValueError(f"Shape mismatch: s_tilde={s_tilde.shape}, h_in={h_in.shape}.")
        if loop_idx < 1:
            raise ValueError(f"loop_idx must be >= 1, got {loop_idx}.")
        # Step 1: leave the first loop pass unmodulated.
        if loop_idx == 1:
            return s_tilde  # (B, T, D)
        # Step 2: compute conditioned scale and input anchor weight.
        params = self.cond_proj(cond)  # (1, 1, 2D)
        state_scale, hin_weight = params.chunk(2, dim=-1)  # (1, 1, D), (1, 1, D)
        # Step 3: normalize recurrent sum, apply conditioned scale, and add input anchor.
        normed = self.norm(s_tilde)  # (B, T, D)
        return normed * (1.0 + state_scale) + hin_weight * h_in  # (B, T, D)
