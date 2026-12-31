"""Search-R1 observation-masked multi-turn clipped surrogate policy loss."""

import torch
import torch.nn as nn
from torch import Tensor


class AgenticLoss(nn.Module):
    """Critic-free asymmetric clipped surrogate strictly masking observation tokens."""

    def __init__(
        self,
        clip_eps_low: float = 0.2,
        clip_eps_high: float = 0.28,
        kl_coeff: float = 0.0,
        adv_eps: float = 1e-6,
    ) -> None:
        """Initialize asymmetric clip bounds, KL weight, and advantage std floor."""
        super().__init__()
        if not (0.0 < clip_eps_low < 1.0 and 0.0 < clip_eps_high < 1.0):
            raise ValueError("clip_eps_low and clip_eps_high must lie strictly in (0, 1).")
        if kl_coeff < 0.0 or adv_eps <= 0.0:
            raise ValueError("kl_coeff must be >= 0 and adv_eps must be > 0.")
        self.clip_eps_low = float(clip_eps_low)
        self.clip_eps_high = float(clip_eps_high)
        self.kl_coeff = float(kl_coeff)
        self.adv_eps = float(adv_eps)

    def compute_advantages(self, rewards: Tensor) -> Tensor:
        """Normalize scalar episode rewards within a group: ``(r - mean) / (std + eps)``."""
        if rewards.ndim != 1:
            raise ValueError(f"Expected 1D group rewards (G,), got {tuple(rewards.shape)}.")
        mean = rewards.mean()  # ()
        std = rewards.std(unbiased=False)  # ()
        return ((rewards - mean) / (std + self.adv_eps)).detach()  # (G,)

    def _validate_shapes(
        self,
        log_probs: Tensor,
        old_log_probs: Tensor,
        rewards: Tensor,
        loss_mask: Tensor,
        ref_log_probs: Tensor | None,
    ) -> None:
        """Validate tensor shapes align across ``(G, T)`` and ``(G,)``."""
        if log_probs.ndim != 2:
            raise ValueError(
                f"Expected 2D log_probs (G, T), got {tuple(log_probs.shape)}."
            )
        if rewards.ndim != 1 or log_probs.shape[0] != rewards.shape[0]:
            raise ValueError(
                f"Batch mismatch: log_probs={tuple(log_probs.shape)}, "
                f"rewards={tuple(rewards.shape)}."
            )
        if log_probs.shape != old_log_probs.shape or log_probs.shape != loss_mask.shape:
            raise ValueError(
                f"Shape mismatch: log_probs={tuple(log_probs.shape)}, "
                f"old_log_probs={tuple(old_log_probs.shape)}, "
                f"loss_mask={tuple(loss_mask.shape)}."
            )
        if ref_log_probs is not None and ref_log_probs.shape != log_probs.shape:
            raise ValueError(
                f"Shape mismatch: ref_log_probs={tuple(ref_log_probs.shape)}, "
                f"log_probs={tuple(log_probs.shape)}."
            )

    def forward(
        self,
        log_probs: Tensor,
        old_log_probs: Tensor,
        rewards: Tensor,
        loss_mask: Tensor,
        ref_log_probs: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Compute masked asymmetric clipped surrogate loss with zero grad on masked tokens."""
        self._validate_shapes(log_probs, old_log_probs, rewards, loss_mask, ref_log_probs)
        # Step 1: compute detached group-relative advantages.
        advantages = self.compute_advantages(rewards).unsqueeze(-1)  # (G, 1)
        # Step 2: compute asymmetric clipped policy ratio objective.
        log_ratio = log_probs - old_log_probs.detach()  # (G, T)
        ratio = torch.exp(log_ratio.clamp(-10.0, 10.0))  # (G, T)
        clipped = ratio.clamp(1.0 - self.clip_eps_low, 1.0 + self.clip_eps_high)  # (G, T)
        pg_loss = -torch.minimum(ratio * advantages, clipped * advantages)  # (G, T)
        # Step 3: add optional unbiased Schulman k3 KL penalty.
        kl = torch.zeros_like(pg_loss)  # (G, T)
        if ref_log_probs is not None and self.kl_coeff > 0.0:
            delta = (ref_log_probs.detach() - log_probs).clamp(-10.0, 10.0)  # (G, T)
            kl = torch.exp(delta) - delta - 1.0  # (G, T)
        per_token = pg_loss + self.kl_coeff * kl  # (G, T)
        # Step 4: strictly mask by loss_mask so masked tokens receive exact zero gradient.
        mask = loss_mask.to(dtype=per_token.dtype, device=per_token.device)  # (G, T)
        denom = mask.sum().clamp_min(1.0)  # ()
        loss = (per_token * mask).sum() / denom  # ()
        mean_kl = (kl * mask).sum() / denom  # ()
        return {"loss": loss, "kl": mean_kl, "mean_reward": rewards.mean()}
