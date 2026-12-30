"""Bits-per-byte (BPB) tokenizer-agnostic language modeling quality metric."""

import math
from typing import Any

from torch import Tensor

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS


def _as_float(value: float | int | Tensor) -> float:
    return float(value.detach().sum().item()) if isinstance(value, Tensor) else float(value)


@METRICS.register("bits_per_byte")
class BitsPerByte(Metric):
    """Computes ``total_nll / (total_bytes * ln(2))`` for cross-tokenizer comparison."""

    def __init__(self) -> None:
        """Initialize NLL and UTF-8 byte accumulators."""
        self._total_nll = 0.0
        self._total_bytes = 0.0

    def update(self, batch_outputs: dict[str, Any]) -> None:
        """Ingest ``total_nll`` (or ``loss`` + ``num_tokens``) and ``num_bytes``."""
        if "num_bytes" not in batch_outputs or batch_outputs["num_bytes"] is None:
            return
        num_bytes = _as_float(batch_outputs["num_bytes"])
        if num_bytes <= 0.0:
            return
        if "total_nll" in batch_outputs and batch_outputs["total_nll"] is not None:
            nll = _as_float(batch_outputs["total_nll"])
        else:
            raw_loss = batch_outputs.get("main_loss")
            if raw_loss is None:
                raw_loss = batch_outputs.get("loss")
            if raw_loss is None:
                return
            loss_val = _as_float(raw_loss)
            num_tokens = _as_float(batch_outputs.get("num_tokens", 1.0))
            nll = loss_val * num_tokens
        if not math.isfinite(nll):
            return
        self._total_nll += nll
        self._total_bytes += num_bytes

    def compute(self) -> dict[str, float]:
        """Return ``{"bits_per_byte": bpb}`` or ``{}`` when no bytes were recorded."""
        if self._total_bytes <= 0.0:
            return {}
        return {"bits_per_byte": self._total_nll / (self._total_bytes * math.log(2.0))}

    def reset(self) -> None:
        """Reset NLL and byte accumulators."""
        self._total_nll = 0.0
        self._total_bytes = 0.0
