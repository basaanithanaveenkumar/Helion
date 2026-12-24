"""Dory 1.0-style normalized-add input injection for recurrent-depth models."""

import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LAYERS


@LAYERS.register("normalized_add")
class NormalizedAdd(nn.Module):
    """Parameter-free ``scale * L2Norm(state + input)`` injection op."""

    input_ports = (
        PortSpec("state", ("B", "T", "D"), "floating"),
        PortSpec("input", ("B", "T", "D"), "floating"),
    )
    output_ports = (PortSpec("tokens", ("B", "T", "D"), "floating"),)

    def __init__(self, eps: float = 1e-6, scale: float = 1.0) -> None:
        """Initialize stability floor ``eps`` and target L2 norm ``scale``."""
        super().__init__()
        if eps <= 0.0:
            raise ValueError(f"eps must be > 0, got {eps}.")
        if scale <= 0.0:
            raise ValueError(f"scale must be > 0, got {scale}.")
        self.eps = eps
        self.scale = scale

    def forward(self, state: Tensor, input: Tensor) -> Tensor:  # noqa: A002
        """Return ``scale * L2Norm(state + input)`` with shape ``(B, T, D)``."""
        orig_dtype = state.dtype
        # Step 1: add recurrent state and fixed input in fp32 for norm stability.
        summed = (state + input).float()  # (B, T, D)
        # Step 2: L2-normalize across the feature axis and scale.
        normed = F.normalize(summed, p=2.0, dim=-1, eps=self.eps) * self.scale  # (B, T, D)
        # Step 3: cast back to input dtype.
        return normed.to(orig_dtype)  # (B, T, D)
