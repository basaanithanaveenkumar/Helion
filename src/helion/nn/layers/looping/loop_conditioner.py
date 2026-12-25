"""Loop-index and loop-budget conditioner MLP for Dory 2.0 looped Transformers."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LAYERS


@LAYERS.register("loop_conditioner")
class LoopConditioner(nn.Module):
    """Encodes normalized loop progress ``[i / k, k / max_loops]`` to ``(1, 1, d_cond)``."""

    input_ports = ()
    output_ports = (PortSpec("output", (1, 1, "C"), "floating"),)

    d_cond: int
    max_loops: int

    def __init__(self, d_cond: int = 128, max_loops: int = 4) -> None:
        """Initialize a two-layer SiLU MLP with a zero-initialized output projection."""
        super().__init__()
        if d_cond <= 0:
            raise ValueError(f"d_cond must be positive, got {d_cond}.")
        if max_loops < 1:
            raise ValueError(f"max_loops must be >= 1, got {max_loops}.")
        self.d_cond = d_cond
        self.max_loops = max_loops
        self.fc1 = nn.Linear(2, d_cond, bias=True)
        self.fc2 = nn.Linear(d_cond, d_cond, bias=True)
        # Zero-init final layer so conditioning is exactly zero at step 0.
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(
        self,
        loop_idx: int,
        total_loops: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        """Return ``(1, 1, d_cond)`` conditioning vector for ``loop_idx`` of ``total_loops``."""
        if not (1 <= loop_idx <= total_loops <= self.max_loops):
            raise ValueError(
                f"Expected 1 <= loop_idx <= total_loops <= {self.max_loops}, "
                f"got loop_idx={loop_idx}, total_loops={total_loops}."
            )
        # Step 1: encode relative progress (i / k) and normalized budget (k / K_max).
        tau = loop_idx / total_loops
        kappa = total_loops / self.max_loops
        features = torch.tensor([tau, kappa], device=device, dtype=dtype)  # (2,)
        # Step 2: project through SiLU MLP to conditioning vector.
        hidden = self.fc1(features)  # (d_cond,)
        hidden = F.silu(hidden)  # (d_cond,)
        cond = self.fc2(hidden)  # (d_cond,)
        return cond.view(1, 1, self.d_cond)  # (1, 1, d_cond)
