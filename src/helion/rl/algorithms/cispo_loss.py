"""Clipped Importance Sampling Policy Optimization (CISPO) loss (MiniMax-M1)."""

import torch
import torch.nn as nn
from torch import Tensor


class CispoLoss(nn.Module):
    """Computes MiniMax-M1 CISPO loss using detached clamped importance weights.

    Unlike PPO/GRPO's ``min`` clip, CISPO multiplies ``log_probs`` by a detached
    clamped importance ratio so rare exploration tokens (``ratio > 1 + clip_eps_high``)
    retain nonzero gradients.
    """

    def __init__(
        self,
        clip_eps_low: float = 1.0,
        clip_eps_high: float = 0.28,
        kl_coeff: float = 0.0,
        adv_eps: float = 1e-6,
    ) -> None:
        """Initialize asymmetric ratio clipping bounds, optional KL weight, and std floor."""
        super().__init__()
        self.clip_eps_low = float(clip_eps_low)
        self.clip_eps_high = float(clip_eps_high)
        self.kl_coeff = float(kl_coeff)
        self.adv_eps = float(adv_eps)

    def compute_advantages(self, rewards: Tensor) -> Tensor:
        """Normalize 1D scalar group rewards: ``(r - mean) / (std + adv_eps)``."""
        if rewards.ndim != 1:
            raise ValueError(f"Expected 1D group rewards (G,), got {tuple(rewards.shape)}.")
        mean = rewards.mean()  # ()
        std = rewards.std(unbiased=False)  # ()
        return (rewards - mean) / (std + self.adv_eps)  # (G,)

    def _compute_kl(self, log_probs: Tensor, ref_log_probs: Tensor | None) -> Tensor:
        """Compute optional unbiased Schulman k3 KL estimate against ``ref_log_probs``."""
        if ref_log_probs is None or self.kl_coeff <= 0.0:
            return torch.zeros_like(log_probs)  # (G, T)
        if ref_log_probs.shape != log_probs.shape:
            raise ValueError(
                f"Shape mismatch: log_probs={tuple(log_probs.shape)}, "
                f"ref_log_probs={tuple(ref_log_probs.shape)}."
            )
        delta = (ref_log_probs - log_probs).clamp(-10.0, 10.0)  # (G, T)
        return torch.exp(delta) - delta - 1.0  # (G, T)

    def _reduce_metrics(
        self,
        per_token: Tensor,
        kl: Tensor,
        ratio: Tensor,
        detached_weight: Tensor,
        rewards: Tensor,
        token_mask: Tensor | None,
    ) -> dict[str, Tensor]:
        """Mask-average CISPO loss, KL, and clipping/exploration diagnostics."""
        mask = (
            torch.ones_like(per_token)
            if token_mask is None
            else token_mask.to(per_token)
        )  # (G, T)
        denom = mask.sum().clamp_min(1.0)  # ()
        min_r = max(0.0, 1.0 - self.clip_eps_low)
        max_r = 1.0 + self.clip_eps_high
        is_clipped = ((ratio < min_r) | (ratio > max_r)).to(per_token.dtype)  # (G, T)
        high_clipped = (ratio > max_r).to(per_token.dtype) * mask  # (G, T)
        high_alive = high_clipped * (detached_weight > 0.0).to(per_token.dtype)  # (G, T)
        high_denom = high_clipped.sum()  # ()
        alive_frac = high_alive.sum() / high_denom.clamp_min(1.0)  # ()
        return {
            "loss": (per_token * mask).sum() / denom,  # ()
            "kl": (kl * mask).sum() / denom,  # ()
            "mean_reward": rewards.mean(),  # ()
            "clipped_token_frac": (is_clipped * mask).sum() / denom,  # ()
            "exploration_grad_alive_frac": alive_frac,  # ()
            "mean_ratio": (ratio.detach() * mask).sum() / denom,  # ()
        }

    def forward(
        self,
        log_probs: Tensor,
        old_log_probs: Tensor,
        rewards: Tensor,
        ref_log_probs: Tensor | None = None,
        token_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Compute CISPO loss and telemetry over a group of ``G`` rollouts of length ``T``."""
        if log_probs.shape != old_log_probs.shape:
            raise ValueError(
                f"Shape mismatch: log_probs={tuple(log_probs.shape)}, "
                f"old_log_probs={tuple(old_log_probs.shape)}."
            )
        if rewards.ndim != 1 or rewards.shape[0] != log_probs.shape[0]:
            raise ValueError(
                f"Expected 1D rewards matching group size {log_probs.shape[0]}, "
                f"got {tuple(rewards.shape)}."
            )
        if token_mask is not None and token_mask.shape != log_probs.shape:
            raise ValueError(
                f"Shape mismatch: log_probs={tuple(log_probs.shape)}, "
                f"token_mask={tuple(token_mask.shape)}."
            )
        # Step 1: normalize rewards across the rollout group and stop gradient on advantages.
        advantages = self.compute_advantages(rewards).detach().unsqueeze(-1)  # (G, 1)
        # Step 2: compute clamped importance ratio and detach it as a pure scalar weight.
        log_ratio = log_probs - old_log_probs  # (G, T)
        ratio = torch.exp(log_ratio.clamp(-10.0, 10.0))  # (G, T)
        min_r = max(0.0, 1.0 - self.clip_eps_low)
        detached_weight = torch.clamp(ratio, min_r, 1.0 + self.clip_eps_high).detach()  # (G, T)
        # Step 3: multiply detached weight by advantage and live log-prob (never kills grad).
        pg_loss = -detached_weight * advantages * log_probs  # (G, T)
        kl = self._compute_kl(log_probs, ref_log_probs)  # (G, T)
        per_token = pg_loss + self.kl_coeff * kl  # (G, T)
        # Step 4: mask-average loss and expose CISPO exploration telemetry.
        return self._reduce_metrics(per_token, kl, ratio, detached_weight, rewards, token_mask)
