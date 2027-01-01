"""Proximal Policy Optimization (PPO) objective with GAE, value clipping, and KL penalty."""

import torch
import torch.nn as nn
from torch import Tensor

from helion.core.registry import LOSSES


@LOSSES.register("ppo_loss")
class PpoLoss(nn.Module):
    """Computes clipped PPO policy loss, clipped critic value loss, entropy bonus, and KL."""

    def __init__(
        self,
        clip_eps: float = 0.2,
        vf_clip_eps: float = 0.2,
        vf_coeff: float = 0.5,
        entropy_coeff: float = 0.01,
        kl_coeff: float = 0.02,
        gamma: float = 1.0,
        gae_lambda: float = 0.95,
        adv_eps: float = 1e-8,
    ) -> None:
        """Validate and store PPO clipping, critic, entropy, KL, and GAE coefficients."""
        super().__init__()
        if not 0.0 < clip_eps < 1.0:
            raise ValueError(f"clip_eps must be in (0, 1), got {clip_eps}.")
        if vf_clip_eps <= 0.0:
            raise ValueError(f"vf_clip_eps must be > 0, got {vf_clip_eps}.")
        if vf_coeff < 0.0 or entropy_coeff < 0.0 or kl_coeff < 0.0:
            raise ValueError("vf_coeff, entropy_coeff, and kl_coeff must be >= 0.")
        if not 0.0 < gamma <= 1.0:
            raise ValueError(f"gamma must be in (0, 1], got {gamma}.")
        if not 0.0 <= gae_lambda <= 1.0:
            raise ValueError(f"gae_lambda must be in [0, 1], got {gae_lambda}.")
        self.clip_eps = float(clip_eps)
        self.vf_clip_eps = float(vf_clip_eps)
        self.vf_coeff = float(vf_coeff)
        self.entropy_coeff = float(entropy_coeff)
        self.kl_coeff = float(kl_coeff)
        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.adv_eps = float(adv_eps)

    def compute_gae(
        self, rewards: Tensor, values: Tensor, mask: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Compute Generalized Advantage Estimation ``(advantages, returns)`` masked to valid steps."""  # noqa: E501
        if rewards.ndim != 2 or rewards.shape != values.shape or rewards.shape != mask.shape:
            raise ValueError(
                f"Expected matching 2D (B, T) tensors, got rewards={tuple(rewards.shape)}, "
                f"values={tuple(values.shape)}, mask={tuple(mask.shape)}."
            )
        # Step 1: allocate advantage buffer and cast mask to floating point.
        batch_size, seq_len = rewards.shape
        valid = mask.to(rewards.dtype)  # (B, T)
        advantages = torch.zeros_like(rewards)  # (B, T)
        running_gae = torch.zeros(batch_size, dtype=rewards.dtype, device=rewards.device)  # (B,)
        # Step 2: run reverse-time GAE recursion over response tokens.
        for t in range(seq_len - 1, -1, -1):
            if t == seq_len - 1:
                next_value = torch.zeros(batch_size, dtype=rewards.dtype, device=rewards.device)  # (B,)  # noqa: E501
                next_mask = torch.zeros(batch_size, dtype=rewards.dtype, device=rewards.device)  # (B,)  # noqa: E501
            else:
                next_value = values[:, t + 1]  # (B,)
                next_mask = valid[:, t + 1]  # (B,)
            delta = rewards[:, t] + self.gamma * next_value * next_mask - values[:, t]  # (B,)
            running_gae = delta + self.gamma * self.gae_lambda * next_mask * running_gae  # (B,)
            running_gae = running_gae * valid[:, t]  # zero out masked positions
            advantages[:, t] = running_gae  # (B,)
        # Step 3: compute critic regression targets and mask both outputs.
        returns = (advantages + values) * valid  # (B, T)
        advantages = advantages * valid  # (B, T)
        return advantages, returns

    def _normalize_advantages(self, advantages: Tensor, mask: Tensor) -> Tensor:
        """Whiten advantages using only unmasked response token positions."""
        denom = mask.sum().clamp_min(1.0)  # ()
        mean = (advantages * mask).sum() / denom  # ()
        centered = (advantages - mean) * mask  # (B, T)
        var = (centered.pow(2)).sum() / denom  # ()
        std = torch.sqrt(var + self.adv_eps)  # ()
        return centered / std  # (B, T)

    def _compute_value_loss(
        self, values: Tensor, old_values: Tensor, returns: Tensor, mask: Tensor, denom: Tensor
    ) -> Tensor:
        """Compute PPO clipped MSE critic loss over masked positions."""
        unclipped_err = (values - returns).pow(2)  # (B, T)
        value_delta = (values - old_values).clamp(-self.vf_clip_eps, self.vf_clip_eps)  # (B, T)
        clipped_values = old_values + value_delta  # (B, T)
        clipped_err = (clipped_values - returns).pow(2)  # (B, T)
        worst_err = torch.maximum(unclipped_err, clipped_err)  # (B, T)
        return 0.5 * (worst_err * mask).sum() / denom  # ()

    def forward(
        self,
        log_probs: Tensor,
        old_log_probs: Tensor,
        values: Tensor,
        old_values: Tensor,
        advantages: Tensor,
        returns: Tensor,
        mask: Tensor,
        ref_log_probs: Tensor | None = None,
        entropy: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Compute total PPO loss plus policy/value/entropy/KL/clip diagnostics."""
        if log_probs.shape != old_log_probs.shape or log_probs.shape != values.shape:
            raise ValueError(
                f"Shape mismatch: log_probs={tuple(log_probs.shape)}, "
                f"old_log_probs={tuple(old_log_probs.shape)}, values={tuple(values.shape)}."
            )
        # Step 1: prepare mask and normalize advantages across valid response tokens.
        valid = mask.to(log_probs.dtype)  # (B, T)
        denom = valid.sum().clamp_min(1.0)  # ()
        norm_adv = self._normalize_advantages(advantages.detach(), valid)  # (B, T)
        # Step 2: compute clipped PPO policy surrogate loss.
        log_ratio = (log_probs - old_log_probs).clamp(-10.0, 10.0)  # (B, T)
        ratio = torch.exp(log_ratio)  # (B, T)
        clipped_ratio = ratio.clamp(1.0 - self.clip_eps, 1.0 + self.clip_eps)  # (B, T)
        surr_unclipped = ratio * norm_adv  # (B, T)
        surr_clipped = clipped_ratio * norm_adv  # (B, T)
        policy_loss = -(torch.minimum(surr_unclipped, surr_clipped) * valid).sum() / denom  # ()
        # Step 3: compute clipped critic value loss.
        value_loss = self._compute_value_loss(values, old_values, returns.detach(), valid, denom)  # ()  # noqa: E501
        # Step 4: compute optional entropy bonus and Schulman k3 KL penalty.
        mean_entropy = (entropy * valid).sum() / denom if entropy is not None else torch.zeros_like(policy_loss)  # ()  # noqa: E501
        if ref_log_probs is not None and self.kl_coeff > 0.0:
            kl_delta = (ref_log_probs - log_probs).clamp(-10.0, 10.0)  # (B, T)
            kl_per_token = torch.exp(kl_delta) - kl_delta - 1.0  # (B, T)
            mean_kl = (kl_per_token * valid).sum() / denom  # ()
        else:
            mean_kl = torch.zeros_like(policy_loss)  # ()
        # Step 5: combine total objective and detached clip fraction.
        total_loss = (
            policy_loss
            + self.vf_coeff * value_loss
            - self.entropy_coeff * mean_entropy
            + self.kl_coeff * mean_kl
        )  # ()
        clipped_hits = ((ratio - 1.0).abs() > self.clip_eps).to(valid.dtype)  # (B, T)
        clip_fraction = (clipped_hits * valid).sum() / denom  # ()
        return {
            "loss": total_loss,
            "policy_loss": policy_loss,
            "value_loss": value_loss,
            "entropy": mean_entropy,
            "kl": mean_kl,
            "clip_fraction": clip_fraction.detach(),
        }
