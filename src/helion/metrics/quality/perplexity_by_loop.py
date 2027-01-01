"""Per-loop perplexity and CE loss quality metric grouped by loop depth (``k=1..N``)."""

import math
from collections.abc import Mapping
from typing import Any

from torch import Tensor

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS


def _as_float(value: float | int | Tensor) -> float:
    return float(value.detach().item()) if isinstance(value, Tensor) else float(value)


@METRICS.register("perplexity_by_loop")
class PerplexityByLoop(Metric):
    """Computes exact per-loop ``perplexity/k{k}``, ``loss_ce/k{k}``, and loop-gain deltas."""

    def __init__(self, max_exponent: float = 80.0) -> None:
        """Initialize per-loop accumulators with overflow clamp ``max_exponent``."""
        if max_exponent <= 0.0:
            raise ValueError(f"max_exponent must be > 0, got {max_exponent}.")
        self.max_exponent = max_exponent
        self._weighted_loss: dict[int, float] = {}
        self._total_weight: dict[int, float] = {}
        self._from_per_loop_nll = False

    def _update_from_per_loop_nll(self, per_loop: Mapping[Any, Any]) -> None:
        """Accumulate exact ``(nll_sum, token_count)`` pairs keyed by integer loop depth ``k``."""
        for raw_k, pair in per_loop.items():
            if isinstance(raw_k, bool):
                continue
            k = int(raw_k)
            if k < 1 or not isinstance(pair, (tuple, list)) or len(pair) != 2:
                continue
            nll = _as_float(pair[0])
            tok = _as_float(pair[1])
            if not (math.isfinite(nll) and math.isfinite(tok)) or tok <= 0.0:
                continue
            self._weighted_loss[k] = self._weighted_loss.get(k, 0.0) + nll
            self._total_weight[k] = self._total_weight.get(k, 0.0) + tok
            self._from_per_loop_nll = True

    def update(self, batch_outputs: dict[str, Any]) -> None:
        """Accumulate exact ``per_loop_nll`` if present, else fall back to ``active_loops``."""
        per_loop = batch_outputs.get("per_loop_nll")
        if isinstance(per_loop, Mapping) and per_loop:
            self._update_from_per_loop_nll(per_loop)
            return
        raw_loss = batch_outputs.get("main_loss")
        if raw_loss is None:
            raw_loss = batch_outputs.get("loss")
        if raw_loss is None:
            return
        raw_k = batch_outputs.get("active_loops")
        if raw_k is None:
            return
        k = int(round(_as_float(raw_k)))
        if k < 1:
            return
        loss_val = _as_float(raw_loss)
        if not math.isfinite(loss_val):
            return
        weight = _as_float(batch_outputs.get("num_tokens", 1.0))
        if not math.isfinite(weight) or weight <= 0.0:
            return
        self._weighted_loss[k] = self._weighted_loss.get(k, 0.0) + loss_val * weight
        self._total_weight[k] = self._total_weight.get(k, 0.0) + weight

    def compute(self) -> dict[str, float]:
        """Return per-loop perplexities (plus ``loss_ce/k{k}`` and loop gain for exact inputs)."""
        out: dict[str, float] = {}
        losses: dict[int, float] = {}
        ppls: dict[int, float] = {}
        valid_ks: list[int] = []
        for k in sorted(self._total_weight):
            total_w = self._total_weight[k]
            if total_w <= 0.0:
                continue
            mean_loss = self._weighted_loss[k] / total_w
            clamped = min(max(mean_loss, -self.max_exponent), self.max_exponent)
            ppl = math.exp(clamped)
            out[f"perplexity/k{k}"] = ppl
            if self._from_per_loop_nll:
                out[f"loss_ce/k{k}"] = mean_loss
            losses[k] = mean_loss
            ppls[k] = ppl
            valid_ks.append(k)
        if self._from_per_loop_nll and len(valid_ks) >= 2:
            k_min, k_max = valid_ks[0], valid_ks[-1]
            out["loop/k1_minus_kmax_loss"] = losses[k_min] - losses[k_max]
            out["loop/kmax_over_k1_ppl"] = ppls[k_max] / max(ppls[k_min], 1e-12)
        return out

    def reset(self) -> None:
        """Reset all per-loop accumulators."""
        self._weighted_loss.clear()
        self._total_weight.clear()
        self._from_per_loop_nll = False
