"""Scalar input reinjection for looped Transformers (Closing the Loop, arXiv:2610.00673)."""

import math

import torch
import torch.nn as nn
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LAYERS


@LAYERS.register("scalar_input_reinjection")
class ScalarInputReinjection(nn.Module):
    """Computes ``w * input + (1 - w) * state`` using a scalar sigmoid-parameterized weight."""

    input_ports = (
        PortSpec("state", ("B", "T", "D"), "floating"),
        PortSpec("input", ("B", "T", "D"), "floating"),
    )
    output_ports = (PortSpec("tokens", ("B", "T", "D"), "floating"),)

    def __init__(self, init_weight: float = 0.5, learnable: bool = True) -> None:
        """Initialize scalar reinjection logit via inverse sigmoid of ``init_weight``."""
        super().__init__()
        if isinstance(init_weight, bool) or not 0.0 < float(init_weight) < 1.0:
            raise ValueError(f"init_weight must be strictly in (0, 1), got {init_weight!r}.")
        self.init_weight = float(init_weight)
        self.learnable = bool(learnable)
        logit_val = math.log(self.init_weight / (1.0 - self.init_weight))
        logit_tensor = torch.tensor(logit_val, dtype=torch.float32)  # ()
        if self.learnable:
            self.weight_logit = nn.Parameter(logit_tensor)
        else:
            self.register_buffer("weight_logit", logit_tensor)

    @property
    def weight(self) -> Tensor:
        """Return scalar reinjection weight ``w = sigmoid(weight_logit)`` in ``(0, 1)``."""
        return torch.sigmoid(self.weight_logit)  # ()

    def forward(self, state: Tensor, input: Tensor) -> Tensor:  # noqa: A002
        """Blend fixed ``input`` and recurrent ``state`` with scalar weight ``w``."""
        # Step 1: map scalar logit into (0, 1) and match state dtype/device.
        w = torch.sigmoid(self.weight_logit).to(dtype=state.dtype, device=state.device)  # ()
        # Step 2: compute convex combination w * input + (1 - w) * state.
        input_term = w * input  # (B, T, D)
        state_term = (1.0 - w) * state  # (B, T, D)
        output = input_term + state_term  # (B, T, D)
        return output  # (B, T, D)
