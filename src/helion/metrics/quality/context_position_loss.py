"""Context-position bucketed cross-entropy loss metric for long-range diagnostics."""

from typing import Any

import torch
from torch import Tensor

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS

_DEFAULT_BUCKETS: tuple[tuple[str, int, int], ...] = (
    ("0_512", 0, 512),
    ("512_2k", 512, 2048),
    ("2k_4k", 2048, 4096),
    ("4k_8k", 4096, 8192),
)


@METRICS.register("context_position_loss")
class ContextPositionLoss(Metric):
    """Tracks masked cross-entropy loss by sequence position bucket (e.g. 0-512, 512-2k)."""

    def __init__(self, buckets: tuple[tuple[str, int, int], ...] | None = None) -> None:
        """Configure ``(label, start_inclusive, end_exclusive)`` token position buckets."""
        self.buckets = tuple(buckets) if buckets is not None else _DEFAULT_BUCKETS
        self._nll_by_bucket: dict[str, float] = {}
        self._tokens_by_bucket: dict[str, float] = {}

    def update(self, batch_outputs: dict[str, Any]) -> None:
        """Ingest ``per_token_loss`` ``(B, T)`` and optional ``loss_mask`` ``(B, T)``."""
        per_token: Tensor | None = batch_outputs.get("per_token_loss")
        if per_token is None or per_token.ndim != 2:
            return
        loss_mask: Tensor | None = batch_outputs.get("loss_mask")
        with torch.no_grad():
            ptl = per_token.detach().float()
            mask = (
                loss_mask.detach().to(device=ptl.device, dtype=torch.float32)
                if loss_mask is not None
                else torch.ones_like(ptl)
            )
            seq_len = int(ptl.shape[1])
            for label, start, end in self.buckets:
                if start >= seq_len:
                    continue
                stop = min(end, seq_len)
                tok = float(mask[:, start:stop].sum().item())
                if tok <= 0.0:
                    continue
                nll = float((ptl[:, start:stop] * mask[:, start:stop]).sum().item())
                self._nll_by_bucket[label] = self._nll_by_bucket.get(label, 0.0) + nll
                self._tokens_by_bucket[label] = self._tokens_by_bucket.get(label, 0.0) + tok

    def compute(self) -> dict[str, float]:
        """Return ``{"pos_loss/<bucket>": mean_loss}`` for each observed bucket."""
        return {
            f"pos_loss/{label}": self._nll_by_bucket[label] / tokens
            for label, _, _ in self.buckets
            if (tokens := self._tokens_by_bucket.get(label, 0.0)) > 0.0
        }

    def reset(self) -> None:
        """Clear position-bucket loss accumulators."""
        self._nll_by_bucket.clear()
        self._tokens_by_bucket.clear()
