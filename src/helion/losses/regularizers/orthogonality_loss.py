"""Soft orthogonality regularizer penalizing deviation of a weight Gram matrix from identity."""

import torch
import torch.nn as nn
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LOSSES


@LOSSES.register("orthogonality_loss")
class OrthogonalityLoss(nn.Module):
    """Penalizes ``coeff * mean((G - I)^2)`` using the smaller Gram matrix of a 2D weight."""

    input_ports = (PortSpec("weight", ("R", "C"), "floating"),)
    output_ports = (PortSpec("loss", (), "floating"),)

    coeff: float

    def __init__(self, coeff: float = 0.0) -> None:
        """Validate non-negative finite orthogonality regularization coefficient."""
        super().__init__()
        if not coeff >= 0.0:
            raise ValueError(f"coeff must be >= 0, got {coeff}.")
        self.coeff = coeff

    def forward(self, weight: Tensor) -> dict[str, Tensor]:
        """Return ``{"loss": ()}`` soft orthogonality penalty computed in float32."""
        # Step 1: validate shape and short-circuit when disabled or empty.
        if weight.ndim != 2:
            raise ValueError(f"weight must be 2D, got shape {tuple(weight.shape)}.")
        if self.coeff == 0.0 or weight.numel() == 0:
            return {"loss": weight.new_zeros((), dtype=torch.float32)}  # ()
        # Step 2: compute the smaller Gram matrix in float32.
        w = weight.float()  # (R, C)
        rows, cols = w.shape
        if rows <= cols:
            gram = w @ w.T  # (R, R)
        else:
            gram = w.T @ w  # (C, C)
        # Step 3: measure mean squared deviation from identity and scale by coeff.
        eye = torch.eye(gram.shape[0], device=gram.device, dtype=gram.dtype)  # (K, K)
        penalty = (gram - eye).pow(2).mean()  # ()
        loss = self.coeff * penalty  # ()
        return {"loss": loss}
