"""Element-wise residual addition layer for Section 9 block wiring."""

from torch import Tensor, nn

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LAYERS


@LAYERS.register("add")
class Add(nn.Module):
    """Element-wise sum of two tensors sharing identical shape and dtype."""

    input_ports = (
        PortSpec("left", ("B", "T", "D"), "floating"),
        PortSpec("right", ("B", "T", "D"), "floating"),
    )
    output_ports = (PortSpec("output", ("B", "T", "D"), "floating"),)

    def forward(self, left: Tensor, right: Tensor) -> Tensor:
        """Add ``left`` and ``right`` element-wise without implicit broadcasting."""
        # Step 1: enforce exact matching shapes so residual bugs fail immediately.
        if left.shape != right.shape:
            raise ValueError(
                f"Add expects identical shapes, got {tuple(left.shape)} and {tuple(right.shape)}."
            )
        # Step 2: compute residual sum.
        return left + right  # (B, T, D)
