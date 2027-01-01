"""Scalar critic value head projecting hidden states to per-token value estimates."""

import torch.nn as nn
from torch import Tensor

from helion.core.registry import BLOCKS


@BLOCKS.register("value_head")
class ValueHead(nn.Module):
    """Projects transformer hidden states ``(B, T, D)`` to scalar token values ``(B, T)``."""

    def __init__(self, model_dim: int, bias: bool = True, init_std: float = 0.01) -> None:
        """Initialize the scalar projection with small weights for stable early PPO updates."""
        super().__init__()
        if model_dim < 1:
            raise ValueError(f"model_dim must be >= 1, got {model_dim}.")
        if init_std <= 0.0:
            raise ValueError(f"init_std must be > 0, got {init_std}.")
        self.model_dim = model_dim
        self.projection = nn.Linear(model_dim, 1, bias=bias)
        nn.init.normal_(self.projection.weight, mean=0.0, std=init_std)
        if self.projection.bias is not None:
            nn.init.zeros_(self.projection.bias)

    def forward(self, tokens: Tensor) -> Tensor:
        """Return per-token scalar value estimates ``(B, T)``."""
        # Step 1: validate input rank and trailing hidden dimension.
        if tokens.ndim != 3 or tokens.shape[-1] != self.model_dim:
            raise ValueError(
                f"Expected tokens (B, T, {self.model_dim}), got {tuple(tokens.shape)}."
            )
        # Step 2: project hidden states to a single scalar per token.
        projected = self.projection(tokens)  # (B, T, 1)
        values = projected.squeeze(-1)  # (B, T)
        return values
