"""Consumed training data domain mix fraction diagnostic metric."""

from typing import Any

from torch import Tensor

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS


@METRICS.register("domain_mix")
class DomainMix(Metric):
    """Tracks actual fraction of tokens/samples consumed per domain."""

    def __init__(self, domain_names: dict[int, str] | None = None) -> None:
        """Configure optional integer-to-name domain mapping."""
        self.domain_names: dict[int, str] = dict(domain_names) if domain_names else {}
        self._counts: dict[str, float] = {}

    def _resolve_name(self, domain_id: int, override: dict[int, str] | None) -> str:
        if override and domain_id in override:
            return override[domain_id]
        if domain_id in self.domain_names:
            return self.domain_names[domain_id]
        return str(domain_id)

    def update(self, batch_outputs: dict[str, Any]) -> None:
        """Ingest ``domain_id`` ``(B,)`` and optional ``loss_mask`` ``(B, T)``."""
        domain_ids: Tensor | None = batch_outputs.get("domain_id")
        if domain_ids is None:
            return
        override = batch_outputs.get("domain_names")
        loss_mask: Tensor | None = batch_outputs.get("loss_mask")
        ids = domain_ids.detach().reshape(-1).cpu().tolist()
        if loss_mask is not None:
            weights = loss_mask.detach().float().sum(dim=-1).cpu().tolist()
        else:
            weights = [1.0] * len(ids)
        for dom_id, weight in zip(ids, weights, strict=True):
            if weight <= 0.0:
                continue
            name = self._resolve_name(int(dom_id), override)
            self._counts[name] = self._counts.get(name, 0.0) + float(weight)

    def compute(self) -> dict[str, float]:
        """Return ``{"domain_mix/<name>": fraction}`` summing to 1.0 across seen domains."""
        total = sum(self._counts.values())
        if total <= 0.0:
            return {}
        return {
            f"domain_mix/{name}": count / total
            for name, count in sorted(self._counts.items())
        }

    def reset(self) -> None:
        """Clear consumed domain counts."""
        self._counts.clear()
