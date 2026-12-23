"""Optional logit z-loss regularizer to prevent uncontrolled logit growth."""

import torch
import torch.nn as nn
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LOSSES


@LOSSES.register("z_loss")
class ZLoss(nn.Module):
    """Penalizes squared log-partition function ``coeff * mean(logsumexp(logits, -1)^2)``."""

    input_ports = (PortSpec("logits", ("...", "V"), "floating"),)
    output_ports = (PortSpec("loss", (), "floating"),)

    coeff: float

    def __init__(self, coeff: float = 1e-4) -> None:
        """Validate non-negative z-loss coefficient."""
        super().__init__()
        if coeff < 0.0:
            raise ValueError(f"coeff must be >= 0, got {coeff}.")
        self.coeff = coeff

    def forward(self, logits: Tensor) -> dict[str, Tensor]:
        """Return ``{"loss": ()}`` bounding logit magnitude."""
        # Step 1: compute log-partition function in float32 and penalize its square.
        log_z = torch.logsumexp(logits.float(), dim=-1)  # (...,)
        loss = self.coeff * log_z.pow(2).mean()  # ()
        return {"loss": loss}
