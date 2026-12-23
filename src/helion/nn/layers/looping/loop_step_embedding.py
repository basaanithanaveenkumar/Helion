"""Learned per-iteration embedding for recurrent/looped Transformer blocks."""

import torch
import torch.nn as nn
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LAYERS


@LAYERS.register("loop_step_embedding")
class LoopStepEmbedding(nn.Module):
    """Adds a zero-initialized learned embedding indexed by the current loop iteration."""

    input_ports = (PortSpec("tokens", ("B", "T", "D"), "floating"),)
    output_ports = (PortSpec("output", ("B", "T", "D"), "floating"),)

    def __init__(self, max_loops: int, model_dim: int) -> None:
        """Initialize ``max_loops`` step vectors of width ``model_dim`` at zero."""
        super().__init__()
        if max_loops < 1:
            raise ValueError(f"max_loops must be >= 1, got {max_loops}.")
        if model_dim < 1:
            raise ValueError(f"model_dim must be >= 1, got {model_dim}.")
        self.max_loops = max_loops
        self.model_dim = model_dim
        self.embedding = nn.Embedding(max_loops, model_dim)
        # Zero-init preserves identity behavior at step 0 of training.
        nn.init.zeros_(self.embedding.weight)

    def forward(self, tokens: Tensor, loop_index: int) -> Tensor:
        """Add the embedding for ``loop_index`` to ``tokens`` of shape ``(B, T, D)``."""
        if not 0 <= loop_index < self.max_loops:
            raise ValueError(
                f"loop_index must be in [0, {self.max_loops - 1}], got {loop_index}."
            )
        # Step 1: fetch the (D,) embedding vector on the active device and dtype.
        idx = torch.tensor(loop_index, device=tokens.device, dtype=torch.long)  # ()
        step_vec = self.embedding(idx).to(tokens.dtype)  # (D,)
        # Step 2: broadcast-add step embedding onto every batch position and token.
        return tokens + step_vec.view(1, 1, self.model_dim)  # (B, T, D)
