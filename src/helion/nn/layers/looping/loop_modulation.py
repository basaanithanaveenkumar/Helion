"""Zero-initialized progress (tau) and budget (kappa) modulation for looped cores."""

import torch
import torch.nn as nn
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LAYERS


@LAYERS.register("loop_modulation")
class LoopModulation(nn.Module):
    """Applies zero-init affine modulation ``(1 + gamma) * x + beta`` from ``[tau, kappa]``."""

    input_ports = (PortSpec("tokens", ("B", "T", "D"), "floating"),)
    output_ports = (PortSpec("output", ("B", "T", "D"), "floating"),)

    def __init__(self, model_dim: int) -> None:
        """Create zero-initialized projection from ``(tau, kappa)`` to ``(gamma, beta)``."""
        super().__init__()
        if model_dim <= 0:
            raise ValueError(f"model_dim must be positive, got {model_dim}.")
        self.model_dim = model_dim
        self.proj = nn.Linear(2, 2 * model_dim, bias=True)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, tokens: Tensor, tau: float = 1.0, kappa: float = 1.0) -> Tensor:
        """Modulate ``tokens`` using normalized step ``tau=i/k`` and budget ``kappa=k/K_max``."""
        # Step 1: encode [tau, kappa] scalar pair on the active device and dtype.
        cond = torch.tensor([tau, kappa], device=tokens.device, dtype=tokens.dtype)  # (2,)
        # Step 2: project to scale/shift (both zero at initialization -> exact identity).
        params = self.proj(cond)  # (2 * D,)
        gamma, beta = params.chunk(2, dim=-1)  # (D,), (D,)
        return tokens * (1.0 + gamma) + beta  # (B, T, D)
