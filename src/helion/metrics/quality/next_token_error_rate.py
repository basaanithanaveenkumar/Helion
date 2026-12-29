"""Next-token prediction error rate quality metric."""

from typing import Any

import torch
from torch import Tensor

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS


@METRICS.register("next_token_error_rate")
class NextTokenErrorRate(Metric):
    """Fraction of non-ignored target tokens whose top-1 prediction is wrong."""

    def __init__(self, ignore_index: int = -100) -> None:
        """Initialize error counter with ignored label index."""
        self.ignore_index = ignore_index
        self._errors = 0
        self._total = 0

    def update(self, batch_outputs: dict[str, Any]) -> None:
        """Ingest ``logits`` + ``labels`` (+ ``loss_mask``) or ``num_errors``/``num_tokens``."""
        if batch_outputs.get("num_errors") is not None and "num_tokens" in batch_outputs:
            self._errors += int(batch_outputs["num_errors"])
            self._total += int(batch_outputs["num_tokens"])
            return
        logits: Tensor | None = batch_outputs.get("logits")
        labels: Tensor | None = batch_outputs.get("labels")
        if logits is None or labels is None:
            return
        with torch.no_grad():
            preds = logits.detach().argmax(dim=-1)
            target = labels.detach().to(device=preds.device)
            valid = target != self.ignore_index
            loss_mask: Tensor | None = batch_outputs.get("loss_mask")
            if loss_mask is not None:
                valid = valid & (loss_mask.detach().to(device=preds.device) > 0)
            mismatches = (preds != target) & valid
            self._errors += int(mismatches.sum().item())
            self._total += int(valid.sum().item())

    def compute(self) -> dict[str, float]:
        """Return ``{"next_token_error_rate": errors / total}`` or ``{}`` if empty."""
        if self._total <= 0:
            return {}
        return {"next_token_error_rate": self._errors / self._total}

    def reset(self) -> None:
        """Reset error and token counters."""
        self._errors = 0
        self._total = 0
