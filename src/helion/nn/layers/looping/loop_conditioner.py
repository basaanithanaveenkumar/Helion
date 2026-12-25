"""Sinusoidal loop-index and loop-budget conditioner MLP for Dory 2.0 / ELR."""

import math

import torch
import torch.nn as nn
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LAYERS


def _sinusoid(value: float, dim: int, device: torch.device) -> Tensor:
    """Encode a scalar in ``[0, 1]`` as a sinusoidal vector of length ``dim``."""
    half = dim // 2
    idx = torch.arange(half, device=device, dtype=torch.float32)  # (half,)
    freqs = torch.exp(-math.log(10000.0) * idx / half)  # (half,)
    angles = 1000.0 * value * freqs  # (half,)
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)  # (dim,)


@LAYERS.register("loop_conditioner")
class LoopConditioner(nn.Module):
    """Maps sinusoidal ``(i / k, k / K_max)`` encodings to ``(1, 1, d_cond)``."""

    input_ports = ()
    output_ports = (PortSpec("output", (1, 1, "C"), "floating"),)

    d_cond: int
    emb_dim: int
    max_loops: int

    def __init__(self, d_cond: int = 256, emb_dim: int = 128, max_loops: int = 4) -> None:
        """Initialize the sinusoidal conditioner MLP with default non-zero weights."""
        super().__init__()
        if d_cond <= 0:
            raise ValueError(f"d_cond must be positive, got {d_cond}.")
        if emb_dim <= 0 or emb_dim % 2 != 0:
            raise ValueError(f"emb_dim must be a positive even integer, got {emb_dim}.")
        if max_loops < 1:
            raise ValueError(f"max_loops must be >= 1, got {max_loops}.")
        self.d_cond = d_cond
        self.emb_dim = emb_dim
        self.max_loops = max_loops
        # Keep default (non-zero) initialization so c_i is informative from step 0.
        self.net = nn.Sequential(
            nn.Linear(2 * emb_dim, d_cond),
            nn.SiLU(),
            nn.Linear(d_cond, d_cond),
        )

    def forward(
        self,
        loop_idx: int,
        total_loops: int,
        max_loops: int | None = None,
    ) -> Tensor:
        """Return ``(1, 1, d_cond)`` conditioning vector for ``loop_idx`` of ``total_loops``."""
        k_max = self.max_loops if max_loops is None else max_loops
        if not (1 <= loop_idx <= total_loops <= k_max):
            raise ValueError(
                f"Expected 1 <= loop_idx <= total_loops <= {k_max}, "
                f"got loop_idx={loop_idx}, total_loops={total_loops}."
            )
        # Step 1: encode relative step (i / k) and normalized budget (k / K_max).
        weight = self.net[0].weight
        step_emb = _sinusoid(loop_idx / total_loops, self.emb_dim, weight.device)  # (emb_dim,)
        budget_emb = _sinusoid(total_loops / k_max, self.emb_dim, weight.device)  # (emb_dim,)
        features = torch.cat([step_emb, budget_emb], dim=-1).to(dtype=weight.dtype)  # (2*emb_dim,)
        # Step 2: project sinusoidal features through the SiLU MLP.
        cond = self.net(features)  # (d_cond,)
        return cond.view(1, 1, self.d_cond)  # (1, 1, d_cond)
