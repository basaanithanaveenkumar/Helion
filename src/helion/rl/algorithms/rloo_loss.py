"""REINFORCE Leave-One-Out (RLOO) unbiased critic-free policy gradient loss."""

import torch
import torch.nn as nn
from torch import Tensor


class RlooLoss(nn.Module):
    """Computes exact unbiased RLOO (arXiv:2402.14740) policy gradient loss per prompt group."""

    def __init__(
        self,
        group_size: int = 4,
        kl_coeff: float = 0.01,
        normalize_by_len: bool = False,
        reward_clip: float = 0.0,
    ) -> None:
        """Initialize group size, optional KL weight, length normalization, and reward clip."""
        super().__init__()
        if group_size < 2:
            raise ValueError(f"group_size must be >= 2 for leave-one-out, got {group_size}.")
        self.group_size = int(group_size)
        self.kl_coeff = float(kl_coeff)
        self.normalize_by_len = bool(normalize_by_len)
        self.reward_clip = float(reward_clip)

    def _reshape_pair(self, log_probs: Tensor, rewards: Tensor) -> tuple[Tensor, Tensor]:
        """Validate and reshape ``log_probs``/``rewards`` into ``(B, G, T)`` and ``(B, G)``."""
        if log_probs.ndim == 2:
            num_seqs, seq_len = log_probs.shape
            if rewards.ndim != 1 or rewards.shape[0] != num_seqs:
                raise ValueError(
                    f"Expected 1D rewards ({num_seqs},) for 2D log_probs, "
                    f"got {tuple(rewards.shape)}."
                )
            if num_seqs < 2 or num_seqs % self.group_size != 0:
                raise ValueError(
                    f"Batch size {num_seqs} must be divisible by group_size={self.group_size}."
                )
            num_groups = num_seqs // self.group_size
            return (
                log_probs.view(num_groups, self.group_size, seq_len),
                rewards.view(num_groups, self.group_size),
            )  # (B, G, T), (B, G)
        if log_probs.ndim == 3:
            num_groups, group_size, _ = log_probs.shape
            if group_size != self.group_size:
                raise ValueError(
                    f"Expected 3D group dimension {self.group_size}, got {group_size}."
                )
            if rewards.shape != (num_groups, group_size):
                raise ValueError(
                    f"Expected rewards ({num_groups}, {group_size}), got {tuple(rewards.shape)}."
                )
            return log_probs, rewards
        raise ValueError(f"Expected 2D or 3D log_probs, got {tuple(log_probs.shape)}.")

    def _canonicalize_inputs(
        self,
        log_probs: Tensor,
        rewards: Tensor,
        ref_log_probs: Tensor | None,
        token_mask: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor | None, Tensor]:
        """Reshape 2D ``(G, T)`` / ``(B*G, T)`` or 3D ``(B, G, T)`` inputs into ``(B, G, T)``."""
        lp, rw = self._reshape_pair(log_probs, rewards)  # (B, G, T), (B, G)
        ref = None
        if ref_log_probs is not None:
            if ref_log_probs.shape != log_probs.shape:
                raise ValueError(
                    f"Shape mismatch: ref_log_probs={tuple(ref_log_probs.shape)}, "
                    f"log_probs={tuple(log_probs.shape)}."
                )
            ref = ref_log_probs.view(lp.shape)  # (B, G, T)
        if token_mask is None:
            return lp, rw, ref, torch.ones_like(lp)  # (B, G, T)
        if token_mask.shape != log_probs.shape:
            raise ValueError(
                f"Shape mismatch: token_mask={tuple(token_mask.shape)}, "
                f"log_probs={tuple(log_probs.shape)}."
            )
        return lp, rw, ref, token_mask.to(lp).view(lp.shape)  # (B, G, T)

    def compute_advantages(self, rewards: Tensor) -> tuple[Tensor, Tensor]:
        """Compute detached leave-one-out advantages and baselines for ``(B, G)`` rewards."""
        if rewards.ndim not in (1, 2):
            raise ValueError(f"Expected 1D (G,) or 2D (B, G) rewards, got {tuple(rewards.shape)}.")
        group_size = rewards.shape[-1]
        if group_size < 2:
            raise ValueError(f"RLOO requires group size >= 2, got {group_size}.")
        shaped = (
            rewards.clamp(-self.reward_clip, self.reward_clip)
            if self.reward_clip > 0.0
            else rewards
        )  # (..., G)
        group_sum = shaped.sum(dim=-1, keepdim=True)  # (..., 1)
        baselines = (group_sum - shaped) / float(group_size - 1)  # (..., G)
        advantages = (shaped - baselines).detach()  # (..., G)
        return advantages, baselines.detach()

    def forward(
        self,
        log_probs: Tensor,
        rewards: Tensor,
        ref_log_probs: Tensor | None = None,
        token_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Compute RLOO loss and diagnostics for (G, T), (B*G, T), or (B, G, T) inputs."""
        # Step 1: reshape inputs to canonical (B, G, T) layout.
        lp, rw, ref, mask = self._canonicalize_inputs(
            log_probs, rewards, ref_log_probs, token_mask
        )  # (B, G, T), (B, G), (B, G, T) | None, (B, G, T)
        # Step 2: compute exact leave-one-out baselines and detached advantages.
        advantages, baselines = self.compute_advantages(rw)  # (B, G), (B, G)
        # Step 3: aggregate per-sequence log-probabilities (sum = exact unbiased REINFORCE).
        seq_log_prob = (lp * mask).sum(dim=-1)  # (B, G)
        if self.normalize_by_len:
            seq_lens = mask.sum(dim=-1).clamp_min(1.0)  # (B, G)
            seq_log_prob = seq_log_prob / seq_lens  # (B, G)
        pg_loss = -(advantages * seq_log_prob).mean()  # ()
        # Step 4: add optional per-token KL penalty against frozen reference policy.
        mean_kl = lp.new_zeros(())  # ()
        if ref is not None:
            kl_tok = lp - ref  # (B, G, T)
            mean_kl = (kl_tok * mask).sum() / mask.sum().clamp_min(1.0)  # ()
        loss = pg_loss + self.kl_coeff * mean_kl  # ()
        return {
            "loss": loss,
            "kl": mean_kl,
            "mean_reward": rw.mean(),
            "baseline_mean": baselines.mean(),
            "advantage_std": advantages.std(unbiased=False),
        }
