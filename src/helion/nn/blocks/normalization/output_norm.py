"""Output normalization block wrapper exposing Section 9.3 ports: tokens -> tokens."""

import torch.nn as nn
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import BLOCKS
from helion.nn.layers.normalization.rms_norm import RMSNorm


@BLOCKS.register("output_norm")
class OutputNorm(nn.Module):
    """Applies final ``RMSNorm`` before LM / MTP heads."""

    input_ports = (PortSpec("tokens", ("B", "T", "D"), "floating"),)
    output_ports = (PortSpec("tokens", ("B", "T", "D"), "floating"),)

    def __init__(self, model_dim: int, eps: float = 1e-6) -> None:
        """Initialize final RMSNorm of width ``model_dim``."""
        super().__init__()
        self.norm = RMSNorm(model_dim, eps=eps)

    def forward(self, tokens: Tensor) -> Tensor:
        """Normalize ``tokens`` ``(B, T, D)`` and return ``(B, T, D)``."""
        return self.norm(tokens)  # (B, T, D)
