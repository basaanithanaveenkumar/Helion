"""Dory 2.0 / ELR loop-conditioned wrapper for a single bare sublayer."""

from collections.abc import Callable

import torch.nn as nn
from torch import Tensor

from helion.core.registry import LAYERS


@LAYERS.register("loop_conditioned_sublayer")
class LoopConditionedSublayer(nn.Module):
    """Applies AdaLN modulation, gated low-rank adapter, and conditioned residual to bare ``fn``."""

    model_dim: int
    d_cond: int
    rank: int

    def __init__(self, model_dim: int, d_cond: int = 256, rank: int = 16) -> None:
        """Initialize zero-init conditioning projections and normal-init low-rank factors."""
        super().__init__()
        if model_dim <= 0:
            raise ValueError(f"model_dim must be positive, got {model_dim}.")
        if d_cond <= 0:
            raise ValueError(f"d_cond must be positive, got {d_cond}.")
        if rank <= 0:
            raise ValueError(f"rank must be positive, got {rank}.")
        self.model_dim = model_dim
        self.d_cond = d_cond
        self.rank = rank
        self.scale = nn.Linear(d_cond, model_dim, bias=False)  # lambda
        self.shift = nn.Linear(d_cond, model_dim, bias=False)  # mu
        self.out = nn.Linear(d_cond, model_dim, bias=False)  # omega
        self.gate = nn.Linear(d_cond, rank, bias=False)  # g
        self.down = nn.Linear(model_dim, rank, bias=False)  # B
        self.up = nn.Linear(rank, model_dim, bias=False)  # A
        # Zero-init conditioning heads so step 0 matches an unconditioned pre-norm residual.
        nn.init.zeros_(self.scale.weight)
        nn.init.zeros_(self.shift.weight)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.gate.weight)
        # Normal-init low-rank matrices so the gated adapter receives immediate gradients.
        nn.init.normal_(self.down.weight, std=0.02)
        nn.init.normal_(self.up.weight, std=0.02)

    def forward(
        self,
        tokens: Tensor,
        cond: Tensor,
        norm: nn.Module,
        fn: Callable[[Tensor], Tensor],
    ) -> Tensor:
        """Normalize, modulate, adapt, run bare ``fn``, and apply conditioned residual."""
        h = norm(tokens)  # (B, T, D)
        h = (1.0 + self.scale(cond)) * h + self.shift(cond)  # (B, T, D)
        h = h + self.up(self.gate(cond) * self.down(h))  # (B, T, D)
        return tokens + (1.0 + self.out(cond)) * fn(h)  # (B, T, D)
