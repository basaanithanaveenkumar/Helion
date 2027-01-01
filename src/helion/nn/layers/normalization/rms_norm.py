"""Root Mean Square Layer Normalization (RMSNorm) layer."""

import torch
import torch.nn as nn
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LAYERS


@LAYERS.register("rms_norm")
class RMSNorm(nn.Module):
    """Normalizes the last dimension by its root mean square in float32."""

    input_ports = (PortSpec("tokens", ("...", "D"), "floating"),)
    output_ports = (PortSpec("output", ("...", "D"), "floating"),)

    dim: int
    eps: float
    weight: nn.Parameter

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        """Validate ``dim > 0`` and ``eps > 0`` and initialize learnable gain."""
        super().__init__()
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}.")
        if eps <= 0.0:
            raise ValueError(f"eps must be positive, got {eps}.")
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, tokens: Tensor) -> Tensor:
        """Normalize ``tokens`` of shape ``(..., dim)`` in float32 and cast back."""
        if tokens.shape[-1] != self.dim:
            raise ValueError(
                f"Expected last dim == {self.dim}, got {tokens.shape[-1]}."
            )
        # Step 1: upcast to float32 for numerically stable variance calculation.
        x_fp32 = tokens.float()  # (..., dim)
        mean_sq = x_fp32.pow(2).mean(dim=-1, keepdim=True)  # (..., 1)
        inv_rms = torch.rsqrt(mean_sq + self.eps)  # (..., 1)
        # Step 2: normalize, scale by learned gain in float32, and cast back to input dtype.
        scaled = (x_fp32 * inv_rms) * self.weight.float()  # (..., dim)
        return scaled.to(dtype=tokens.dtype)  # (..., dim)
