"""L2 normalization layer for stabilizing recurrent/looped hidden states."""

import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LAYERS


@LAYERS.register("l2_norm")
class L2Norm(nn.Module):
    """Parameter-free L2 normalization across the last (feature) dimension."""

    input_ports = (PortSpec("tokens", ("...", "D"), "floating"),)
    output_ports = (PortSpec("output", ("...", "D"), "floating"),)

    def __init__(self, eps: float = 1e-6, scale: float = 1.0) -> None:
        """Initialize L2 normalization with stability floor ``eps`` and output ``scale``."""
        super().__init__()
        if eps <= 0.0:
            raise ValueError(f"eps must be > 0, got {eps}.")
        if scale <= 0.0:
            raise ValueError(f"scale must be > 0, got {scale}.")
        self.eps = eps
        self.scale = scale

    def forward(self, tokens: Tensor) -> Tensor:
        """Normalize ``tokens`` along the last dimension to L2 norm ``scale``."""
        # Step 1: upcast to fp32 so the squared-sum norm does not overflow or underflow.
        orig_dtype = tokens.dtype
        hidden = tokens.float()  # (..., D)
        # Step 2: divide each vector by max(||x||_2, eps) and multiply by scale.
        normed = F.normalize(hidden, p=2.0, dim=-1, eps=self.eps) * self.scale  # (..., D)
        # Step 3: cast back to the caller's original dtype.
        return normed.to(orig_dtype)  # (..., D)
