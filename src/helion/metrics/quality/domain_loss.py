"""Per-domain cross-entropy loss metric (e.g., english, code, math)."""

from typing import Any

import torch
from torch import Tensor

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS


@METRICS.register("domain_loss")
class DomainLoss(Metric):
    """Tracks masked cross-entropy loss broken down by sample ``domain_id``."""

    def __init__(self, domain_names: dict[int, str] | None = None) -> None:
        """Configure optional mapping from integer domain IDs to human-readable names."""
        self.domain_names: dict[int, str] = dict(domain_names) if domain_names else {}
        self._nll_by_domain: dict[str, float] = {}
        self._tokens_by_domain: dict[str, float] = {}

    def _resolve_name(self, domain_id: int, override: dict[int, str] | None) -> str:
        if override and domain_id in override:
            return override[domain_id]
        if domain_id in self.domain_names:
            return self.domain_names[domain_id]
        return str(domain_id)

    def update(self, batch_outputs: dict[str, Any]) -> None:
        """Ingest ``per_token_loss`` ``(B, T)``, optional ``loss_mask``, and ``domain_id``."""
        per_token: Tensor | None = batch_outputs.get("per_token_loss")
        domain_ids: Tensor | None = batch_outputs.get("domain_id")
        if per_token is None or domain_ids is None:
            return
        override = batch_outputs.get("domain_names")
        loss_mask: Tensor | None = batch_outputs.get("loss_mask")
        with torch.no_grad():
            ptl = per_token.detach().float()
            mask = (
                loss_mask.detach().to(device=ptl.device, dtype=torch.float32)
                if loss_mask is not None
                else torch.ones_like(ptl)
            )
            sample_nll = (ptl * mask).sum(dim=-1).cpu().tolist()
            sample_tok = mask.sum(dim=-1).cpu().tolist()
            ids = domain_ids.detach().reshape(-1).cpu().tolist()
        for dom_id, nll, tok in zip(ids, sample_nll, sample_tok, strict=True):
            if tok <= 0.0:
                continue
            name = self._resolve_name(int(dom_id), override)
            self._nll_by_domain[name] = self._nll_by_domain.get(name, 0.0) + float(nll)
            self._tokens_by_domain[name] = self._tokens_by_domain.get(name, 0.0) + float(tok)

    def compute(self) -> dict[str, float]:
        """Return ``{"domain_loss/<name>": mean_loss}`` for each observed domain."""
        return {
            f"domain_loss/{name}": self._nll_by_domain[name] / tokens
            for name, tokens in sorted(self._tokens_by_domain.items())
            if tokens > 0.0
        }

    def reset(self) -> None:
        """Clear per-domain loss accumulators."""
        self._nll_by_domain.clear()
        self._tokens_by_domain.clear()
