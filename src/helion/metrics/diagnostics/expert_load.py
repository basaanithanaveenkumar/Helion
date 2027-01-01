"""MoE expert load imbalance, entropy, share bounds, dead-expert, and aux-loss metric."""

import math
from typing import Any

import torch
from torch import Tensor

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS


def _as_float(value: float | int | Tensor) -> float:
    return float(value.detach().item()) if isinstance(value, Tensor) else float(value)


@METRICS.register("expert_load")
class ExpertLoad(Metric):
    """Measures expert routing imbalance, normalized entropy, shares, dead experts, and aux loss."""

    def __init__(self, dead_threshold: float = 1e-4) -> None:
        """Configure threshold below which an expert is counted as dead."""
        if dead_threshold < 0.0:
            raise ValueError(f"dead_threshold must be >= 0, got {dead_threshold}.")
        self.dead_threshold = dead_threshold
        self._layer_sums: dict[int, Tensor] = {}
        self._layer_counts: dict[int, int] = {}
        self._aux_sum = 0.0
        self._aux_count = 0

    def update(self, batch_outputs: dict[str, Any]) -> None:
        """Ingest ``expert_load`` routing fractions and optional scalar ``moe_aux_loss``."""
        loads = batch_outputs.get("expert_load")
        if loads:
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
        raw_aux = batch_outputs.get("moe_aux_loss")
        if raw_aux is not None:
            aux_val = _as_float(raw_aux)
            if math.isfinite(aux_val):
                self._aux_sum += aux_val
                self._aux_count += 1

    def compute(self) -> dict[str, float]:
        """Return MoE routing health scalars and optional ``moe/aux_loss``."""
        result: dict[str, float] = {}
        if self._layer_sums:
            imbalances: list[float] = []
            entropies: list[float] = []
            min_shares: list[float] = []
            max_shares: list[float] = []
            total_dead = 0
            for idx in sorted(self._layer_sums):
                avg_load = self._layer_sums[idx] / float(self._layer_counts[idx])
                mean_val = float(avg_load.mean().item())
                max_val = float(avg_load.max().item())
                imbalances.append(max_val / mean_val if mean_val > 0.0 else 0.0)
                total_dead += int((avg_load <= self.dead_threshold).sum().item())
                clamped = avg_load.clamp_min(0.0)
                total_mass = float(clamped.sum().item())
                num_experts = int(avg_load.numel())
                if total_mass > 0.0:
                    probs = clamped / total_mass
                    min_shares.append(float(probs.min().item()))
                    max_shares.append(float(probs.max().item()))
                    if num_experts > 1:
                        pos = probs[probs > 0.0]
                        entropy = float(-(pos * pos.log()).sum().item())
                        entropies.append(entropy / math.log(float(num_experts)))
                    else:
                        entropies.append(1.0)
                else:
                    min_shares.append(0.0)
                    max_shares.append(0.0)
                    entropies.append(0.0)
            result["expert_load/imbalance"] = sum(imbalances) / len(imbalances)
            result["expert_load/dead_experts"] = float(total_dead)
            result["expert_load/entropy_norm"] = sum(entropies) / len(entropies)
            result["expert_load/min_share"] = min(min_shares)
            result["expert_load/max_share"] = max(max_shares)
        if self._aux_count > 0:
            result["moe/aux_loss"] = self._aux_sum / float(self._aux_count)
        return result

    def reset(self) -> None:
        """Clear accumulated MoE load and aux-loss statistics."""
        self._layer_sums.clear()
        self._layer_counts.clear()
        self._aux_sum = 0.0
        self._aux_count = 0
