"""Smoothed exit-weighted per-loop objective loss (Closing the Loop, arXiv:2610.00673)."""

import torch
import torch.nn as nn
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LOSSES


@LOSSES.register("smoothed_exit_loss")
class SmoothedExitLoss(nn.Module):
    """Weights per-loop losses using ``q_tilde = (1 - epsilon) * q_exit + epsilon / K``."""

    input_ports = (
        PortSpec("step_losses", ("B", "T", "K"), "floating"),
        PortSpec("exit_probs", ("B", "T", "K"), "floating"),
        PortSpec("loss_mask", ("B", "T"), "floating", optional=True),
    )
    output_ports = (
        PortSpec("loss", (), "floating"),
        PortSpec("smoothed_exit_entropy", (), "floating"),
        PortSpec("min_exit_prob", (), "floating"),
    )

    def __init__(self, epsilon: float = 0.05, eps: float = 1e-8) -> None:
        """Validate smoothing floor ``epsilon`` in ``[0, 1]`` and numerical floor ``eps``."""
        super().__init__()
        if isinstance(epsilon, bool) or not 0.0 <= float(epsilon) <= 1.0:
            raise ValueError(f"epsilon must be in [0.0, 1.0], got {epsilon!r}.")
        if isinstance(eps, bool) or float(eps) <= 0.0:
            raise ValueError(f"eps must be > 0, got {eps!r}.")
        self.epsilon = float(epsilon)
        self.eps = float(eps)

    def forward(
        self,
        step_losses: Tensor,
        exit_probs: Tensor,
        loss_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Return smoothed weighted loss, smoothed exit entropy, and minimum exit prob."""
        # Step 1: normalize exit probabilities and apply uniform floor epsilon / K.
        probs = exit_probs.float().clamp_min(0.0)  # (B, T, K)
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(self.eps)  # (B, T, K)
        num_loops = probs.shape[-1]
        uniform_floor = self.epsilon / float(num_loops)
        smoothed = (1.0 - self.epsilon) * probs + uniform_floor  # (B, T, K)
        # Step 2: compute weighted per-token loss and NaN-safe smoothed entropy.
        loss_tok = (smoothed * step_losses.float()).sum(dim=-1)  # (B, T)
        log_q = smoothed.clamp_min(self.eps).log()  # (B, T, K)
        safe_lp = torch.where(smoothed > 0, log_q, log_q.new_zeros(()))  # (B, T, K)
        entropy_tok = -(smoothed * safe_lp).sum(dim=-1)  # (B, T)
        # Step 3: average over valid tokens when a mask is supplied.
        if loss_mask is not None:
            weights = loss_mask.float()  # (B, T)
            denom = weights.sum().clamp_min(1.0)  # ()
            loss = (loss_tok * weights).sum() / denom  # ()
            entropy = (entropy_tok * weights).sum() / denom  # ()
            valid = weights > 0  # (B, T)
            min_prob = smoothed[valid].min() if valid.any() else smoothed.min()  # ()
        else:
            loss = loss_tok.mean()  # ()
            entropy = entropy_tok.mean()  # ()
            min_prob = smoothed.min()  # ()
        return {
            "loss": loss,
            "smoothed_exit_entropy": entropy,
            "min_exit_prob": min_prob,
        }
