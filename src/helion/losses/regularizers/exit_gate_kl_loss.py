"""Exit-gate KL regularization loss (Closing the Loop, arXiv:2610.00673)."""

from typing import Literal

import torch
import torch.nn as nn
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LOSSES


@LOSSES.register("exit_gate_kl_loss")
class ExitGateKlLoss(nn.Module):
    """Computes ``beta * KL(exit_probs || prior)`` with NaN-safe entropy diagnostics."""

    input_ports = (
        PortSpec("exit_probs", ("B", "T", "K"), "floating"),
        PortSpec("loss_mask", ("B", "T"), "floating", optional=True),
    )
    output_ports = (
        PortSpec("loss", (), "floating"),
        PortSpec("raw_kl", (), "floating"),
        PortSpec("exit_entropy", (), "floating"),
        PortSpec("expected_loops", (), "floating"),
    )

    def __init__(
        self,
        beta: float = 0.15,
        prior_type: Literal["uniform", "geometric"] = "uniform",
        prior_p: float = 0.2,
        eps: float = 1e-8,
    ) -> None:
        """Validate KL weight, prior distribution type, geometric parameter, and eps."""
        super().__init__()
        if isinstance(beta, bool) or float(beta) < 0.0:
            raise ValueError(f"beta must be >= 0, got {beta!r}.")
        if prior_type not in ("uniform", "geometric"):
            raise ValueError(f"prior_type must be 'uniform' or 'geometric', got {prior_type!r}.")
        if isinstance(prior_p, bool) or not 0.0 < float(prior_p) < 1.0:
            raise ValueError(f"prior_p must be strictly in (0, 1), got {prior_p!r}.")
        if isinstance(eps, bool) or float(eps) <= 0.0:
            raise ValueError(f"eps must be > 0, got {eps!r}.")
        self.beta = float(beta)
        self.prior_type = prior_type
        self.prior_p = float(prior_p)
        self.eps = float(eps)

    def _build_prior(self, num_loops: int, device: torch.device) -> Tensor:
        """Construct normalized target prior distribution over ``1..num_loops``."""
        if self.prior_type == "uniform":
            return torch.full((num_loops,), 1.0 / float(num_loops), device=device)  # (K,)
        indices = torch.arange(num_loops, device=device, dtype=torch.float32)  # (K,)
        raw = self.prior_p * ((1.0 - self.prior_p) ** indices)  # (K,)
        return raw / raw.sum().clamp_min(self.eps)  # (K,)

    def _masked_mean(self, values: Tensor, loss_mask: Tensor | None) -> Tensor:
        """Average per-token tensor ``(B, T)`` over valid tokens when masked."""
        if loss_mask is None:
            return values.mean()  # ()
        weights = loss_mask.float()  # (B, T)
        denom = weights.sum().clamp_min(1.0)  # ()
        return (values * weights).sum() / denom  # ()

    def forward(
        self,
        exit_probs: Tensor,
        loss_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Return weighted KL loss, raw KL, exit entropy, and expected loop depth."""
        # Step 1: normalize exit probabilities in float32.
        probs = exit_probs.float().clamp_min(0.0)  # (B, T, K)
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(self.eps)  # (B, T, K)
        num_loops = probs.shape[-1]
        # Step 2: compute NaN-safe log-probabilities and entropy (zero where prob == 0).
        log_probs = probs.clamp_min(self.eps).log()  # (B, T, K)
        safe_lp = torch.where(probs > 0, log_probs, log_probs.new_zeros(()))  # (B, T, K)
        entropy_tok = -(probs * safe_lp).sum(dim=-1)  # (B, T)
        # Step 3: compute KL(q || prior) and expected loop depth per token.
        prior = self._build_prior(num_loops, probs.device)  # (K,)
        prior_lp = prior.clamp_min(self.eps).log()  # (K,)
        kl_tok = (probs * (safe_lp - prior_lp)).sum(dim=-1)  # (B, T)
        steps = torch.arange(1, num_loops + 1, device=probs.device, dtype=torch.float32)  # (K,)
        loops_tok = (probs * steps).sum(dim=-1)  # (B, T)
        # Step 4: reduce over tokens (masked when supplied) and scale KL by beta.
        raw_kl = self._masked_mean(kl_tok, loss_mask)  # ()
        exit_entropy = self._masked_mean(entropy_tok, loss_mask)  # ()
        expected_loops = self._masked_mean(loops_tok, loss_mask)  # ()
        return {
            "loss": raw_kl * self.beta,
            "raw_kl": raw_kl,
            "exit_entropy": exit_entropy,
            "expected_loops": expected_loops,
        }
