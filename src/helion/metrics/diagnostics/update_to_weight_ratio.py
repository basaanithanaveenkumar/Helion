"""Parameter update-to-weight L2 norm ratio diagnostic metric."""

from typing import Any

from torch import Tensor

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS


def _as_float(value: float | int | Tensor) -> float:
    return float(value.detach().item()) if isinstance(value, Tensor) else float(value)


@METRICS.register("update_to_weight_ratio")
class UpdateToWeightRatio(Metric):
    """Tracks ``||delta_w|| / ||w||`` to detect over- or under-sized learning rates."""

    def __init__(self) -> None:
        """Initialize ratio accumulator."""
        self._ratio_sum = 0.0
        self._count = 0

    def update(self, batch_outputs: dict[str, Any]) -> None:
        """Ingest ``update_to_weight_ratio`` or (``update_norm``, ``weight_norm``)."""
        if (
            "update_to_weight_ratio" in batch_outputs
            and batch_outputs["update_to_weight_ratio"] is not None
        ):
            self._ratio_sum += _as_float(batch_outputs["update_to_weight_ratio"])
            self._count += 1
            return
        upd = batch_outputs.get("update_norm")
        wt = batch_outputs.get("weight_norm")
        if upd is not None and wt is not None:
            wt_val = _as_float(wt)
            if wt_val > 0.0:
                self._ratio_sum += _as_float(upd) / wt_val
                self._count += 1

    def compute(self) -> dict[str, float]:
        """Return ``{"update_to_weight_ratio": mean_ratio}`` or ``{}`` if empty."""
        if self._count <= 0:
            return {}
        return {"update_to_weight_ratio": self._ratio_sum / self._count}

    def reset(self) -> None:
        """Clear accumulated ratios."""
        self._ratio_sum = 0.0
        self._count = 0
