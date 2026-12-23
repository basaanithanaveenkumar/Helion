"""PonderNet-style KL regularization loss against a truncated geometric halting prior."""

import torch
import torch.nn as nn
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LOSSES


@LOSSES.register("ponder_loss")
class PonderLoss(nn.Module):
    """Computes ``coeff * KL(halting_probs || Geometric_truncated(prior_p))``."""

    input_ports = (
        PortSpec("halting_probs", ("B", "T", "K"), "floating"),
        PortSpec("loss_mask", ("B", "T"), "floating", optional=True),
    )
    output_ports = (
        PortSpec("loss", (), "floating"),
        PortSpec("raw_kl", (), "floating"),
        PortSpec("expected_loops", (), "floating"),
    )

    def __init__(self, prior_p: float = 0.2, coeff: float = 0.01, eps: float = 1e-8) -> None:
        """Initialize geometric prior probability ``prior_p`` and scaling weight ``coeff``."""
        super().__init__()
        if not 0.0 < prior_p < 1.0:
            raise ValueError(f"prior_p must be in (0, 1), got {prior_p}.")
        if coeff < 0.0:
            raise ValueError(f"coeff must be >= 0, got {coeff}.")
        self.prior_p = prior_p
        self.coeff = coeff
        self.eps = eps

    def _geometric_prior(self, num_steps: int, device: torch.device) -> Tensor:
        """Build truncated geometric distribution over ``1..num_steps`` summing to 1."""
        k = torch.arange(num_steps, device=device, dtype=torch.float32)  # (K,)
        raw = self.prior_p * ((1.0 - self.prior_p) ** k)  # (K,)
        return raw / raw.sum().clamp_min(self.eps)  # (K,) normalized prior

    def forward(
        self, halting_probs: Tensor, loss_mask: Tensor | None = None
    ) -> dict[str, Tensor]:
        """Return weighted KL loss, raw KL divergence, and mean expected loop depth."""
        # Step 1: upcast halting probabilities and clamp away from zero for log stability.
        probs = halting_probs.float().clamp_min(self.eps)  # (B, T, K)
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(self.eps)  # (B, T, K)
        num_steps = probs.shape[-1]
        # Step 2: compute per-token KL(probs || geometric_prior).
        prior = self._geometric_prior(num_steps, probs.device)  # (K,)
        kl_per_token = (probs * (probs.log() - prior.log())).sum(dim=-1)  # (B, T)
        # Step 3: average over valid tokens when a mask is supplied.
        steps = torch.arange(1, num_steps + 1, device=probs.device, dtype=torch.float32)  # (K,)
        loops_per_token = (probs * steps).sum(dim=-1)  # (B, T)
        if loss_mask is not None:
            weights = loss_mask.float()  # (B, T)
            denom = weights.sum().clamp_min(1.0)  # ()
            raw_kl = (kl_per_token * weights).sum() / denom  # ()
            expected_loops = (loops_per_token * weights).sum() / denom  # ()
        else:
            raw_kl = kl_per_token.mean()  # ()
            expected_loops = loops_per_token.mean()  # ()
        return {
            "loss": raw_kl * self.coeff,
            "raw_kl": raw_kl,
            "expected_loops": expected_loops,
        }
