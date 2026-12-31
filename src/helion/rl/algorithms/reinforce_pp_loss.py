"""REINFORCE++ policy gradient loss with per-token KL shaping and global whitening."""

import torch
import torch.nn as nn
from torch import Tensor


class ReinforcePpLoss(nn.Module):
    """Computes REINFORCE++ (arXiv:2501.03262) clipped loss with global advantage whitening."""

    def __init__(
        self,
        clip_eps: float = 0.2,
        kl_coeff: float = 0.01,
        global_adv_norm: bool = True,
        reward_clip: float = 10.0,
        adv_eps: float = 1e-6,
    ) -> None:
        """Initialize PPO clip range, KL shaping weight, whitening mode, and reward clip."""
        super().__init__()
        self.clip_eps = float(clip_eps)
        self.kl_coeff = float(kl_coeff)
        self.global_adv_norm = bool(global_adv_norm)
        self.reward_clip = float(reward_clip)
        self.adv_eps = float(adv_eps)

    def _validate_inputs(
        self,
        log_probs: Tensor,
        rewards: Tensor,
        ref_log_probs: Tensor | None,
        token_mask: Tensor | None,
    ) -> Tensor:
        """Validate tensor ranks/shapes and return a floating mask of shape ``(N, T)``."""
        if log_probs.ndim != 2:
            raise ValueError(f"Expected 2D log_probs (N, T), got {tuple(log_probs.shape)}.")
        if rewards.ndim != 1 or rewards.shape[0] != log_probs.shape[0]:
            raise ValueError(
                f"Expected 1D rewards ({log_probs.shape[0]},), got {tuple(rewards.shape)}."
            )
        if ref_log_probs is not None and ref_log_probs.shape != log_probs.shape:
            raise ValueError(
                f"Shape mismatch: ref_log_probs={tuple(ref_log_probs.shape)}, "
                f"log_probs={tuple(log_probs.shape)}."
            )
        if token_mask is None:
            return torch.ones_like(log_probs)  # (N, T)
        if token_mask.shape != log_probs.shape:
            raise ValueError(
                f"Shape mismatch: token_mask={tuple(token_mask.shape)}, "
                f"log_probs={tuple(log_probs.shape)}."
            )
        return token_mask.to(log_probs)  # (N, T)

    def compute_returns(
        self,
        log_probs: Tensor,
        rewards: Tensor,
        ref_log_probs: Tensor | None = None,
        token_mask: Tensor | None = None,
    ) -> Tensor:
        """Compute reverse cumulative returns ``G_t`` with per-token KL reward shaping."""
        mask = self._validate_inputs(log_probs, rewards, ref_log_probs, token_mask)  # (N, T)
        num_seqs, seq_len = log_probs.shape
        # Step 1: optionally clamp scalar outcome rewards.
        shaped_rewards = rewards.to(log_probs.dtype)  # (N,)
        if self.reward_clip > 0.0:
            shaped_rewards = shaped_rewards.clamp(-self.reward_clip, self.reward_clip)  # (N,)
        # Step 2: subtract per-token KL penalty when a reference policy is provided.
        token_rewards = torch.zeros_like(log_probs)  # (N, T)
        if ref_log_probs is not None and self.kl_coeff > 0.0:
            kl_penalty = self.kl_coeff * (log_probs - ref_log_probs)  # (N, T)
            token_rewards = -kl_penalty * mask  # (N, T)
        # Step 3: place outcome reward at each sequence's last valid token index.
        positions = torch.arange(seq_len, device=log_probs.device)  # (T,)
        valid_pos = torch.where(mask > 0, positions.unsqueeze(0), -1)  # (N, T)
        last_idx = valid_pos.max(dim=-1).values  # (N,)
        has_valid = last_idx >= 0  # (N,)
        safe_idx = last_idx.clamp_min(0)  # (N,)
        seq_rows = torch.arange(num_seqs, device=log_probs.device)  # (N,)
        outcome = torch.where(has_valid, shaped_rewards, shaped_rewards.new_zeros(()))  # (N,)
        token_rewards = token_rewards.clone()  # (N, T)
        token_rewards[seq_rows, safe_idx] = token_rewards[seq_rows, safe_idx] + outcome  # (N, T)
        # Step 4: reverse cumulative sum (gamma=1.0) masked to valid tokens.
        rev_cumsum = torch.cumsum(torch.flip(token_rewards, dims=[1]), dim=1)  # (N, T)
        returns = torch.flip(rev_cumsum, dims=[1])  # (N, T)
        return returns * mask  # (N, T)

    def normalize_advantages(
        self,
        returns: Tensor,
        token_mask: Tensor | None = None,
    ) -> Tensor:
        """Globally whiten ``returns`` across valid tokens (or return detached raw returns)."""
        detached = returns.detach()  # (N, T)
        if not self.global_adv_norm:
            return detached  # (N, T)
        mask = (
            torch.ones_like(detached)
            if token_mask is None
            else token_mask.to(detached)
        )  # (N, T)
        denom = mask.sum().clamp_min(1.0)  # ()
        mean = (detached * mask).sum() / denom  # ()
        centered = (detached - mean) * mask  # (N, T)
        var = (centered * centered).sum() / denom  # ()
        std = torch.sqrt(var.clamp_min(0.0))  # ()
        return ((detached - mean) / (std + self.adv_eps)) * mask  # (N, T)

    def _clipped_surrogate(
        self,
        log_probs: Tensor,
        old_log_probs: Tensor,
        advantages: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Compute per-token PPO clipped surrogate loss and clipped-token indicator."""
        log_ratio = (log_probs - old_log_probs).clamp(-10.0, 10.0)  # (N, T)
        ratio = torch.exp(log_ratio)  # (N, T)
        clipped = ratio.clamp(1.0 - self.clip_eps, 1.0 + self.clip_eps)  # (N, T)
        pg_loss = -torch.minimum(ratio * advantages, clipped * advantages)  # (N, T)
        is_clipped = ((ratio - 1.0).abs() > self.clip_eps).to(log_probs.dtype)  # (N, T)
        return pg_loss, is_clipped

    def forward(
        self,
        log_probs: Tensor,
        old_log_probs: Tensor,
        rewards: Tensor,
        ref_log_probs: Tensor | None = None,
        token_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Compute REINFORCE++ loss and diagnostics (loss, kl, reward, adv_std, clip_frac)."""
        if old_log_probs.shape != log_probs.shape:
            raise ValueError(
                f"Shape mismatch: log_probs={tuple(log_probs.shape)}, "
                f"old_log_probs={tuple(old_log_probs.shape)}."
            )
        mask = self._validate_inputs(log_probs, rewards, ref_log_probs, token_mask)  # (N, T)
        returns = self.compute_returns(log_probs, rewards, ref_log_probs, mask)  # (N, T)
        advantages = self.normalize_advantages(returns, mask)  # (N, T)
        pg_loss, is_clipped = self._clipped_surrogate(
            log_probs, old_log_probs, advantages
        )  # (N, T), (N, T)
        denom = mask.sum().clamp_min(1.0)  # ()
        loss = (pg_loss * mask).sum() / denom  # ()
        kl_tok = (
            (log_probs - ref_log_probs)
            if ref_log_probs is not None
            else torch.zeros_like(log_probs)
        )  # (N, T)
        mean_kl = (kl_tok * mask).sum() / denom  # ()
        adv_mean = (advantages * mask).sum() / denom  # ()
        adv_var = (((advantages - adv_mean) * mask).pow(2)).sum() / denom  # ()
        return {
            "loss": loss,
            "kl": mean_kl,
            "mean_reward": rewards.to(log_probs.dtype).mean(),
            "adv_std": torch.sqrt(adv_var.clamp_min(0.0)),
            "clip_frac": (is_clipped * mask).sum() / denom,
        }
