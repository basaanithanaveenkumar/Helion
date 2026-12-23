"""MoE expert load imbalance and dead-expert count diagnostic metric."""

from typing import Any

import torch
from torch import Tensor

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS


@METRICS.register("expert_load")
class ExpertLoad(Metric):
    """Measures expert routing imbalance (max/mean ratio) and dead experts across MoE layers."""

    def __init__(self, dead_threshold: float = 1e-4) -> None:
        """Configure threshold below which an expert is counted as dead."""
        if dead_threshold < 0.0:
            raise ValueError(f"dead_threshold must be >= 0, got {dead_threshold}.")
        self.dead_threshold = dead_threshold
        self._layer_sums: dict[int, Tensor] = {}
        self._layer_counts: dict[int, int] = {}

    def update(self, batch_outputs: dict[str, Any]) -> None:
        """Ingest ``expert_load`` (list of 1D ``(E,)`` routing-fraction tensors)."""
        loads = batch_outputs.get("expert_load")
        if not loads:
            return
        seq = loads if isinstance(loads, (list, tuple)) else [loads]
        for idx, item in enumerate(seq):
            vec = (
                item.detach().float().cpu()
                if isinstance(item, Tensor)
                else torch.as_tensor(item, dtype=torch.float32)
            )
            if vec.numel() == 0:
                continue
            if idx in self._layer_sums:
                self._layer_sums[idx] = self._layer_sums[idx] + vec
                self._layer_counts[idx] += 1
            else:
                self._layer_sums[idx] = vec.clone()
                self._layer_counts[idx] = 1

    def compute(self) -> dict[str, float]:
        """Return ``{"expert_load/imbalance": ..., "expert_load/dead_experts": ...}``."""
        if not self._layer_sums:
            return {}
        imbalances: list[float] = []
        total_dead = 0
        for idx in sorted(self._layer_sums):
            avg_load = self._layer_sums[idx] / float(self._layer_counts[idx])
            mean_val = float(avg_load.mean().item())
            max_val = float(avg_load.max().item())
            imbalances.append(max_val / mean_val if mean_val > 0.0 else 0.0)
            total_dead += int((avg_load <= self.dead_threshold).sum().item())
        return {
            "expert_load/imbalance": sum(imbalances) / len(imbalances),
            "expert_load/dead_experts": float(total_dead),
        }

    def reset(self) -> None:
        """Clear accumulated MoE load statistics."""
        self._layer_sums.clear()
        self._layer_counts.clear()
