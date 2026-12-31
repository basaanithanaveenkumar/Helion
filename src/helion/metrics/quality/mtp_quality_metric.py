"""Zero-overhead MTP quality metric reporting CE loss, perplexity, BPB, and loss ratio."""

import math
from typing import Any

from torch import Tensor

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS


def _as_float(value: float | int | Tensor) -> float:
    """Convert scalar float, int, or Tensor (detached) to Python float without warnings."""
    return float(value.detach().item()) if isinstance(value, Tensor) else float(value)


@METRICS.register("mtp_quality")
class MtpQualityMetric(Metric):
    """Aggregates MTP cross-entropy, perplexity, bits-per-byte, and ratio to main CE loss."""

    def __init__(self) -> None:
        """Initialize per-offset loss, main loss, token, and byte accumulators."""
        self._offset_sums: dict[int, float] = {}
        self._offset_counts: dict[int, int] = {}
        self._main_sum = 0.0
        self._main_count = 0
        self._total_tokens = 0.0
        self._total_bytes = 0.0

    def update(self, batch_outputs: dict[str, Any]) -> None:
        """Ingest MTP offset losses and optional main loss, token count, and byte count."""
        per_offset = batch_outputs.get("mtp_per_offset_loss")
        if not isinstance(per_offset, dict) or not per_offset:
            return
        for offset, val in per_offset.items():
            key = int(offset)
            self._offset_sums[key] = self._offset_sums.get(key, 0.0) + _as_float(val)
            self._offset_counts[key] = self._offset_counts.get(key, 0) + 1
        main_loss = batch_outputs.get("main_loss")
        if main_loss is not None:
            self._main_sum += _as_float(main_loss)
            self._main_count += 1
        n_tok = batch_outputs.get("num_tokens")
        n_bytes = batch_outputs.get("num_bytes")
        if n_tok is not None:
            self._total_tokens += _as_float(n_tok)
        if n_bytes is not None:
            raw_b = n_bytes.sum() if isinstance(n_bytes, Tensor) else n_bytes
            self._total_bytes += _as_float(raw_b)

    def compute(self) -> dict[str, float]:
        """Return MTP quality metric dict, or ``{}`` when no MTP step was recorded."""
        if not self._offset_sums:
            return {}
        result: dict[str, float] = {}
        offset_means: list[float] = []
        for offset in sorted(self._offset_sums):
            count = self._offset_counts[offset]
            if count > 0:
                avg = self._offset_sums[offset] / float(count)
                offset_means.append(avg)
                result[f"mtp/offset_loss/{offset}"] = avg
                result[f"mtp/offset_perplexity/{offset}"] = math.exp(min(avg, 80.0))
        if not offset_means:
            return {}
        mean_ce = sum(offset_means) / float(len(offset_means))
        result["mtp/loss_ce"] = mean_ce
        result["mtp/perplexity"] = math.exp(min(mean_ce, 80.0))
        if self._total_bytes > 0.0 and self._total_tokens > 0.0:
            bytes_per_tok = self._total_bytes / self._total_tokens
            result["mtp/bits_per_byte"] = mean_ce / (bytes_per_tok * math.log(2.0))
        if self._main_count > 0:
            mean_main = self._main_sum / float(self._main_count)
            if mean_main > 0.0:
                result["mtp/loss_ratio"] = mean_ce / mean_main
        return result

    def reset(self) -> None:
        """Reset all accumulated MTP quality statistics."""
        self._offset_sums.clear()
        self._offset_counts.clear()
        self._main_sum = 0.0
        self._main_count = 0
        self._total_tokens = 0.0
        self._total_bytes = 0.0
