"""RLP clipped surrogate loss with unbiased group-relative advantage and optional KL."""

from typing import Literal

import torch
import torch.nn as nn
from torch import Tensor

AdvantageMode = Literal["unbiased", "grpo_zscore"]


class RlpLoss(nn.Module):
    """Computes asymmetric clipped policy gradient loss over thought tokens only."""

    def __init__(
        self,
        advantage_mode: AdvantageMode = "unbiased",
        clip_eps_low: float = 0.2,
        clip_eps_high: float = 0.28,
        kl_coeff: float = 0.0,
        adv_eps: float = 1e-6,
    ) -> None:
        """Initialize advantage estimator, asymmetric clip bounds, and optional KL weight."""
        super().__init__()
        if advantage_mode not in ("unbiased", "grpo_zscore"):
            raise ValueError(
                f"advantage_mode must be 'unbiased' or 'grpo_zscore', got {advantage_mode!r}."
            )
        self.advantage_mode: AdvantageMode = advantage_mode
        self.clip_eps_low = float(clip_eps_low)
        self.clip_eps_high = float(clip_eps_high)
        self.kl_coeff = float(kl_coeff)
        self.adv_eps = float(adv_eps)

    def compute_advantages(self, rewards: Tensor) -> Tensor:
        """Compute detached group-relative advantages ``(G,)`` from scalar rewards ``(G,)``."""
        if rewards.ndim != 1:
            raise ValueError(f"Expected 1D group rewards (G,), got {tuple(rewards.shape)}.")
        group_size = rewards.shape[0]
        if group_size < 2:
            raise ValueError(
                f"Group size must be >= 2 for advantage computation, got {group_size}."
            )
        detached = rewards.detach().float()  # (G,)
        mean = detached.mean()  # ()
        if self.advantage_mode == "unbiased":
            scale = float(group_size) / float(group_size - 1)
            return scale * (detached - mean)  # (G,)
        std = detached.std(unbiased=False)  # ()
        return (detached - mean) / (std + self.adv_eps)  # (G,)

    def _reduce_per_rollout(
        self,
        per_token: Tensor,
        thought_mask: Tensor | None,
    ) -> Tensor:
        """Average token losses within each rollout, then across valid rollouts."""
        if thought_mask is None:
            return per_token.mean()  # ()
        mask = thought_mask.to(per_token)  # (G, L)
        counts = mask.sum(dim=-1)  # (G,)
        valid_rows = counts > 0  # (G,)
        if not valid_rows.any():
            return per_token.sum() * 0.0  # ()
        per_rollout = (per_token * mask).sum(dim=-1) / counts.clamp_min(1.0)  # (G,)
        return per_rollout[valid_rows].mean()  # ()

    def forward(
        self,
        log_probs: Tensor,
        old_log_probs: Tensor,
        rewards: Tensor,
        thought_mask: Tensor | None = None,
        ref_log_probs: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Compute RLP surrogate loss, mean KL, mean reward, and advantage stats."""
        if log_probs.shape != old_log_probs.shape:
            raise ValueError(
                f"Shape mismatch: log_probs={tuple(log_probs.shape)}, "
                f"old_log_probs={tuple(old_log_probs.shape)}."
            )
        # Step 1: compute detached group-relative advantages.
        advantages = self.compute_advantages(rewards)  # (G,)
        adv_col = advantages.unsqueeze(-1).to(log_probs.dtype)  # (G, 1)
        # Step 2: compute asymmetric PPO/DAPO clipped surrogate per thought token.
        log_ratio = log_probs - old_log_probs.detach()  # (G, L)
        ratio = torch.exp(log_ratio.clamp(-10.0, 10.0))  # (G, L)
        clipped = ratio.clamp(1.0 - self.clip_eps_low, 1.0 + self.clip_eps_high)  # (G, L)
        pg_loss = -torch.minimum(ratio * adv_col, clipped * adv_col)  # (G, L)
        # Step 3: add optional Schulman k3 KL penalty against reference policy.
        kl = torch.zeros_like(pg_loss)  # (G, L)
        if ref_log_probs is not None and self.kl_coeff > 0.0:
            delta = (ref_log_probs.detach() - log_probs).clamp(-10.0, 10.0)  # (G, L)
            kl = torch.exp(delta) - delta - 1.0  # (G, L)
        per_token = pg_loss + self.kl_coeff * kl  # (G, L)
        # Step 4: per-rollout masked mean averaged across valid rollouts.
        loss = self._reduce_per_rollout(per_token, thought_mask)  # ()
        mean_kl = self._reduce_per_rollout(kl, thought_mask)  # ()
        return {
            "loss": loss,
            "kl": mean_kl,
            "mean_reward": rewards.detach().mean(),
            "advantages": advantages,
        }
