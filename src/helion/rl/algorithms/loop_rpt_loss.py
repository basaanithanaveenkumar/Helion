"""Unbiased group-relative latent RL loss for LoopRPT (arXiv:2603.19714)."""

import torch
import torch.nn as nn
from torch import Tensor


class LoopRptLoss(nn.Module):
    """Asymmetric clipped surrogate over latent log-probs minus exit-entropy bonus."""

    def __init__(
        self,
        clip_eps_low: float = 0.2,
        clip_eps_high: float = 0.28,
        exit_entropy_coeff: float = 0.01,
        eps: float = 1e-8,
    ) -> None:
        """Validate asymmetric clipping bounds, entropy bonus coeff, and numerical floor."""
        super().__init__()
        if isinstance(clip_eps_low, bool) or not 0.0 < float(clip_eps_low) < 1.0:
            raise ValueError(f"clip_eps_low must be in (0, 1), got {clip_eps_low!r}.")
        if isinstance(clip_eps_high, bool) or not 0.0 < float(clip_eps_high) < 1.0:
            raise ValueError(f"clip_eps_high must be in (0, 1), got {clip_eps_high!r}.")
        if isinstance(exit_entropy_coeff, bool) or float(exit_entropy_coeff) < 0.0:
            raise ValueError(f"exit_entropy_coeff must be >= 0, got {exit_entropy_coeff!r}.")
        if isinstance(eps, bool) or float(eps) <= 0.0:
            raise ValueError(f"eps must be > 0, got {eps!r}.")
        self.clip_eps_low = float(clip_eps_low)
        self.clip_eps_high = float(clip_eps_high)
        self.exit_entropy_coeff = float(exit_entropy_coeff)
        self.eps = float(eps)

    def compute_advantages(self, rewards: Tensor) -> Tensor:
        """Compute detached unbiased group-relative advantage ``G/(G-1) * (r - mean(r))``."""
        if rewards.ndim < 1 or rewards.shape[0] < 2:
            raise ValueError(
                f"Expected rewards with group size G >= 2 on dim 0, got {tuple(rewards.shape)}."
            )
        group_size = float(rewards.shape[0])
        scale = group_size / (group_size - 1.0)
        mean_r = rewards.float().mean(dim=0, keepdim=True)  # (1, ...)
        centered = rewards.float() - mean_r  # (G, ...)
        return (scale * centered).detach()  # (G, ...)

    def _safe_entropy(self, exit_probs: Tensor) -> Tensor:
        """Compute NaN-safe Shannon entropy of normalized ``exit_probs``."""
        probs = exit_probs.float().clamp_min(0.0)  # (..., K)
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(self.eps)  # (..., K)
        log_q = probs.clamp_min(self.eps).log()  # (..., K)
        safe_lp = torch.where(probs > 0, log_q, log_q.new_zeros(()))  # (..., K)
        return -(probs * safe_lp).sum(dim=-1).mean()  # ()

    def _reduce_masked(
        self, pg_tok: Tensor, is_clipped: Tensor, token_mask: Tensor | None
    ) -> tuple[Tensor, Tensor]:
        """Average policy loss and clip fraction over valid tokens when masked."""
        if token_mask is None:
            return pg_tok.mean(), is_clipped.mean()  # (), ()
        mask = token_mask.float()  # (G, ...)
        denom = mask.sum().clamp_min(1.0)  # ()
        return (pg_tok * mask).sum() / denom, (is_clipped * mask).sum() / denom  # (), ()

    def forward(
        self,
        log_probs: Tensor,
        old_log_probs: Tensor,
        rewards: Tensor,
        exit_probs: Tensor | None = None,
        token_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Return dict with loss, policy_loss, exit_entropy, mean_advantage, and clip_fraction."""
        if log_probs.shape != old_log_probs.shape:
            raise ValueError(
                f"Shape mismatch: log_probs={tuple(log_probs.shape)}, "
                f"old_log_probs={tuple(old_log_probs.shape)}."
            )
        # Step 1: compute detached unbiased group-relative advantages and broadcast.
        advantages = self.compute_advantages(rewards)  # (G, ...)
        while advantages.ndim < log_probs.ndim:
            advantages = advantages.unsqueeze(-1)  # (G, ..., 1)
        # Step 2: asymmetric clipped surrogate over latent log-prob ratios.
        log_ratio = (log_probs.float() - old_log_probs.float()).clamp(-10.0, 10.0)  # (G, ...)
        ratio = torch.exp(log_ratio)  # (G, ...)
        low, high = 1.0 - self.clip_eps_low, 1.0 + self.clip_eps_high
        clipped = ratio.clamp(low, high)  # (G, ...)
        pg_tok = -torch.minimum(ratio * advantages, clipped * advantages)  # (G, ...)
        is_clipped = ((ratio < low) | (ratio > high)).float()  # (G, ...)
        # Step 3: average over valid tokens and subtract safe exit-entropy bonus.
        policy_loss, clip_frac = self._reduce_masked(pg_tok, is_clipped, token_mask)  # (), ()
        exit_entropy = (
            self._safe_entropy(exit_probs) if exit_probs is not None else policy_loss.new_zeros(())
        )  # ()
        total_loss = policy_loss - self.exit_entropy_coeff * exit_entropy  # ()
        return {
            "loss": total_loss,
            "policy_loss": policy_loss,
            "exit_entropy": exit_entropy,
            "mean_advantage": advantages.mean(),
            "clip_fraction": clip_frac,
        }
