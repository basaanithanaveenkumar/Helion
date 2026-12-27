"""ELR loop-entry modulation for recurrent state stabilization."""

import torch.nn as nn
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LAYERS


@LAYERS.register("entry_modulation")
class EntryModulation(nn.Module):
    """Applies conditioned RMS scaling and input re-injection for loops ``i >= 2``."""

    input_ports = (
        PortSpec("s_tilde", ("B", "T", "D"), "floating"),
        PortSpec("h_in", ("B", "T", "D"), "floating"),
        PortSpec("cond", (1, 1, "C"), "floating"),
    )
    output_ports = (PortSpec("output", ("B", "T", "D"), "floating"),)

    model_dim: int
    d_cond: int
    eps: float

    def __init__(self, model_dim: int, d_cond: int = 256, eps: float = 1e-6) -> None:
        """Initialize zero-init conditioned scale and input re-injection projections."""
        super().__init__()
        if model_dim <= 0:
            raise ValueError(f"model_dim must be positive, got {model_dim}.")
        if d_cond <= 0:
            raise ValueError(f"d_cond must be positive, got {d_cond}.")
        self.model_dim = model_dim
        self.d_cond = d_cond
        self.eps = eps
        self.scale = nn.Linear(d_cond, model_dim, bias=False)
        self.reinject = nn.Linear(d_cond, model_dim, bias=False)
        # Zero-init so entry modulation starts as pure RMS-normalized s_tilde.
        nn.init.zeros_(self.scale.weight)
        nn.init.zeros_(self.reinject.weight)

    def forward(
        self,
        s_tilde: Tensor,
        h_in: Tensor,
        cond: Tensor,
        loop_idx: int = 2,
    ) -> Tensor:
        """Return ``s_tilde`` on loop 1; conditioned RMS-scaled sum + anchor for ``i >= 2``."""
        if s_tilde.shape != h_in.shape:
            raise ValueError(f"Shape mismatch: s_tilde={s_tilde.shape}, h_in={h_in.shape}.")
        if loop_idx < 1:
            raise ValueError(f"loop_idx must be >= 1, got {loop_idx}.")
        # Step 1: on loop 1, state == h_in so s_tilde == 2 * h_in; halve to avoid 2x scale jump.
        if loop_idx == 1:
            return 0.5 * s_tilde  # (B, T, D)
        # Step 2: compute RMS normalization of the recurrent sum.
        rms = s_tilde.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()  # (B, T, 1)
        normed = s_tilde / rms  # (B, T, D)
        # Step 3: apply conditioned scaling and input anchor re-injection.
        gain = 1.0 + self.scale(cond)  # (1, 1, D)
        anchor_weight = self.reinject(cond)  # (1, 1, D)
        return gain * normed + anchor_weight * h_in  # (B, T, D)
