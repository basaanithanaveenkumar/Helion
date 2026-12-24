"""Mean reduction loss op for aggregating per-layer auxiliary losses."""

import torch.nn as nn
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LOSSES


@LOSSES.register("mean")
class MeanLoss(nn.Module):
    """Reduces a tensor of per-layer or per-element loss values to a scalar mean."""

    input_ports = (PortSpec("values", ("...",), "floating"),)
    output_ports = (PortSpec("loss", (), "floating"),)

    def forward(self, values: Tensor) -> dict[str, Tensor]:
        """Return ``{"loss": ()}`` equal to the float32 mean of ``values``."""
        # Step 1: guard empty tensors and compute mean in float32 for numerical stability.
        if values.numel() == 0:
            return {"loss": values.new_zeros((), dtype=values.dtype)}
        loss = values.float().mean()  # () scalar mean in fp32
        return {"loss": loss}
