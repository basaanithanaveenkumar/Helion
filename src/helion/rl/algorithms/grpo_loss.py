"""Group Relative Policy Optimization (GRPO) clipped surrogate loss with optional KL."""

import torch
import torch.nn as nn
from torch import Tensor


class GrpoLoss(nn.Module):
    """Computes clipped GRPO policy loss using group-normalized scalar rewards."""

    def __init__(
        self,
        clip_eps: float = 0.2,
        kl_coeff: float = 0.01,
        adv_eps: float = 1e-6,
    ) -> None:
        """Initialize PPO-style clipping epsilon, reference KL weight, and std floor."""
        super().__init__()
        self.clip_eps = float(clip_eps)
        self.kl_coeff = float(kl_coeff)
        self.adv_eps = float(adv_eps)

    def compute_advantages(self, rewards: Tensor) -> Tensor:
        """Normalize scalar rewards within a rollout group: ``(r - mean) / (std + eps)``."""
        if rewards.ndim != 1:
            raise ValueError(f"Expected 1D group rewards (G,), got {tuple(rewards.shape)}.")
        mean = rewards.mean()  # ()
        std = rewards.std(unbiased=False)  # ()
        return (rewards - mean) / (std + self.adv_eps)  # (G,)

    def forward(
        self,
        log_probs: Tensor,
        old_log_probs: Tensor,
        rewards: Tensor,
        ref_log_probs: Tensor | None = None,
        token_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Compute GRPO surrogate + optional KL penalty over a group of ``G`` rollouts."""
        if log_probs.shape != old_log_probs.shape:
            raise ValueError(
                f"Shape mismatch: log_probs={tuple(log_probs.shape)}, "
                f"old_log_probs={tuple(old_log_probs.shape)}."
            )
        # Step 1: normalize rewards across the rollout group.
        advantages = self.compute_advantages(rewards).unsqueeze(-1)  # (G, 1)
        # Step 2: compute clipped policy ratio objective per token.
        log_ratio = log_probs - old_log_probs  # (G, T)
        ratio = torch.exp(log_ratio.clamp(-10.0, 10.0))  # (G, T)
        clipped = ratio.clamp(1.0 - self.clip_eps, 1.0 + self.clip_eps)  # (G, T)
        pg_loss = -torch.minimum(ratio * advantages, clipped * advantages)  # (G, T)
        # Step 3: add optional unbiased Schulman k3 KL estimate against reference policy.
        kl = torch.zeros_like(pg_loss)  # (G, T)
        if ref_log_probs is not None and self.kl_coeff > 0.0:
            delta = (ref_log_probs - log_probs).clamp(-10.0, 10.0)  # (G, T)
            kl = torch.exp(delta) - delta - 1.0  # (G, T)
        per_token = pg_loss + self.kl_coeff * kl  # (G, T)
        # Step 4: mask-average across valid response tokens.
        if token_mask is not None:
            mask = token_mask.to(per_token)  # (G, T)
            denom = mask.sum().clamp_min(1.0)  # ()
            loss = (per_token * mask).sum() / denom  # ()
            mean_kl = (kl * mask).sum() / denom  # ()
        else:
            loss = per_token.mean()  # ()
            mean_kl = kl.mean()  # ()
        return {"loss": loss, "kl": mean_kl, "mean_reward": rewards.mean()}
