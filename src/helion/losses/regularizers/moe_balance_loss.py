"""Sequence-level MoE load-balancing auxiliary loss regularizer."""

import torch.nn as nn
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LOSSES


@LOSSES.register("moe_balance_loss")
class MoeBalanceLoss(nn.Module):
    """Scales MoE sequence-level auxiliary balance loss by ``coeff``."""

    input_ports = (PortSpec("seq_aux_loss", (), "floating"),)
    output_ports = (PortSpec("loss", (), "floating"),)

    coeff: float

    def __init__(self, coeff: float = 1e-4) -> None:
        """Validate non-negative MoE balance coefficient."""
        super().__init__()
        if coeff < 0.0:
            raise ValueError(f"coeff must be >= 0, got {coeff}.")
        self.coeff = coeff

    def forward(self, seq_aux_loss: Tensor) -> dict[str, Tensor]:
        """Return ``{"loss": ()}``."""
        # Step 1: scale auxiliary MoE balance loss by configured coefficient.
        loss = self.coeff * seq_aux_loss.float()  # ()
        return {"loss": loss}
