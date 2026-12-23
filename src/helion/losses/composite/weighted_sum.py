"""Weighted sum combinator for named scalar losses."""

import torch.nn as nn
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LOSSES


@LOSSES.register("weighted_sum")
class WeightedSum(nn.Module):
    """Computes ``sum(weights[name] * losses[name])`` over named scalar loss tensors."""

    input_ports = (PortSpec("losses", (), "floating", variadic=True),)
    output_ports = (PortSpec("loss", (), "floating"),)

    weights: dict[str, float]

    def __init__(self, weights: dict[str, float]) -> None:
        """Validate non-empty weights mapping."""
        super().__init__()
        if not weights:
            raise ValueError("weights must be non-empty.")
        self.weights = {str(k): float(v) for k, v in weights.items()}

    def forward(self, losses: dict[str, Tensor]) -> dict[str, Tensor]:
        """Return ``{"loss": ()}``."""
        # Step 1: validate that every configured weight key is present.
        missing = [k for k in self.weights if k not in losses]
        if missing:
            raise KeyError(f"Missing loss keys in WeightedSum: {missing}.")
        # Step 2: accumulate weighted scalar losses.
        total: Tensor | None = None
        for name, weight in self.weights.items():
            term = weight * losses[name]  # ()
            total = term if total is None else total + term  # ()
        assert total is not None
        return {"loss": total}
