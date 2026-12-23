"""Learned per-token halting gate for opt-in Adaptive/Dynamic Halting loops."""

import torch
import torch.nn as nn
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LAYERS
from helion.nn.layers.normalization.rms_norm import RMSNorm


@LAYERS.register("halting_gate")
class HaltingGate(nn.Module):
    """Maps hidden states to per-token halting probabilities ``lambda_k`` in ``(0, 1)``."""

    input_ports = (PortSpec("tokens", ("B", "T", "D"), "floating"),)
    output_ports = (PortSpec("halting_prob", ("B", "T", 1), "floating"),)

    def __init__(self, model_dim: int, bias_init: float = -2.0) -> None:
        """Build RMSNorm -> Linear(D, 1) -> sigmoid with negative default bias."""
        super().__init__()
        if model_dim < 1:
            raise ValueError(f"model_dim must be >= 1, got {model_dim}.")
        self.norm = RMSNorm(model_dim)
        self.proj = nn.Linear(model_dim, 1, bias=True)
        # Negative bias keeps initial halting probability low so tokens explore deeper loops.
        nn.init.zeros_(self.proj.weight)
        nn.init.constant_(self.proj.bias, bias_init)

    def forward(self, tokens: Tensor) -> Tensor:
        """Return per-token halting probability ``(B, T, 1)`` in ``(0, 1)``."""
        # Step 1: normalize token representations before scoring halt readiness.
        normed = self.norm(tokens)  # (B, T, D)
        # Step 2: project each token to a scalar halting logit.
        logits = self.proj(normed)  # (B, T, 1)
        # Step 3: squash logits into probabilities in (0, 1).
        return torch.sigmoid(logits)  # (B, T, 1)
