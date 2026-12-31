"""Group Sequence Policy Optimization (GSPO) loss (Zheng et al., 2025)."""

from typing import Literal

import torch
import torch.nn as nn
from torch import Tensor

_LOG_RATIO_CLAMP = 10.0


def _masked_std(values: Tensor, mask: Tensor) -> Tensor:
    """Compute population standard deviation over masked entries; zero if empty."""
    count = mask.sum()  # ()
    if float(count.item()) <= 0.0:
        return values.new_zeros(())  # ()
    denom = count.clamp_min(1.0)  # ()
    mean = (values * mask).sum() / denom  # ()
    diff = (values - mean) * mask  # same as values
    var = (diff * diff).sum() / denom  # ()
    return torch.sqrt(var)  # ()


class GspoLoss(nn.Module):
    """Computes sequence-level clipped GSPO policy loss with optional KL penalty."""

    def __init__(
        self,
        clip_eps_low: float = 3e-4,
        clip_eps_high: float = 4e-4,
        kl_coeff: float = 0.0,
        adv_eps: float = 1e-6,
        variant: Literal["sequence", "token_sg"] = "sequence",
    ) -> None:
        """Initialize asymmetric sequence-level clipping bounds and loss variant."""
        super().__init__()
        if not (0.0 < clip_eps_low < 1.0) or not (0.0 < clip_eps_high < 1.0):
            raise ValueError("clip_eps_low and clip_eps_high must lie strictly in (0, 1).")
        if kl_coeff < 0.0:
            raise ValueError(f"kl_coeff must be >= 0, got {kl_coeff}.")
        if adv_eps <= 0.0:
            raise ValueError(f"adv_eps must be > 0, got {adv_eps}.")
        if variant not in ("sequence", "token_sg"):
            raise ValueError(f"Unsupported GSPO variant '{variant}'.")
        self.clip_eps_low = float(clip_eps_low)
        self.clip_eps_high = float(clip_eps_high)
        self.kl_coeff = float(kl_coeff)
        self.adv_eps = float(adv_eps)
        self.variant: Literal["sequence", "token_sg"] = variant

    def compute_advantages(self, rewards: Tensor) -> Tensor:
        """Normalize scalar rewards within a rollout group: ``(r - mean) / (std + eps)``."""
        if rewards.ndim != 1:
            raise ValueError(f"Expected 1D group rewards (G,), got {tuple(rewards.shape)}.")
        mean = rewards.mean()  # ()
        std = rewards.std(unbiased=False)  # ()
        return ((rewards - mean) / (std + self.adv_eps)).detach()  # (G,)

    def _validate_inputs(
        self,
        log_probs: Tensor,
        old_log_probs: Tensor,
        rewards: Tensor,
        ref_log_probs: Tensor | None,
        token_mask: Tensor | None,
    ) -> None:
        """Validate tensor ranks and matching batch/sequence dimensions."""
        if log_probs.ndim != 2:
            raise ValueError(f"Expected 2D log_probs (G, T), got {tuple(log_probs.shape)}.")
        if log_probs.shape != old_log_probs.shape:
            raise ValueError(
                f"Shape mismatch: log_probs={tuple(log_probs.shape)}, "
                f"old_log_probs={tuple(old_log_probs.shape)}."
            )
        if rewards.ndim != 1 or rewards.shape[0] != log_probs.shape[0]:
            raise ValueError(
                f"Expected rewards shape ({log_probs.shape[0]},), got {tuple(rewards.shape)}."
            )
        if ref_log_probs is not None and ref_log_probs.shape != log_probs.shape:
            raise ValueError(
                f"ref_log_probs shape {tuple(ref_log_probs.shape)} != {tuple(log_probs.shape)}."
            )
        if token_mask is not None and token_mask.shape != log_probs.shape:
            raise ValueError(
                f"token_mask shape {tuple(token_mask.shape)} != {tuple(log_probs.shape)}."
            )

    def _sequence_surrogate(
        self,
        seq_ratio: Tensor,
        advantages: Tensor,
        valid_seq_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Compute sequence-level clipped surrogate loss and clip fraction."""
        low = 1.0 - self.clip_eps_low
        high = 1.0 + self.clip_eps_high
        clipped = seq_ratio.clamp(low, high)  # (G,)
        unclipped_obj = seq_ratio * advantages  # (G,)
        clipped_obj = clipped * advantages  # (G,)
        pg_seq = -torch.minimum(unclipped_obj, clipped_obj)  # (G,)
        seq_denom = valid_seq_mask.sum().clamp_min(1.0)  # ()
        pg_loss = (pg_seq * valid_seq_mask).sum() / seq_denom  # ()
        was_clipped = ((seq_ratio < low) | (seq_ratio > high)).to(seq_ratio)  # (G,)
        clip_frac = (was_clipped * valid_seq_mask).sum() / seq_denom  # ()
        return pg_loss, clip_frac

    def _token_sg_surrogate(
        self,
        log_probs: Tensor,
        seq_ratio: Tensor,
        advantages: Tensor,
        mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Compute GSPO-token stop-gradient surrogate loss and clip fraction."""
        low = 1.0 - self.clip_eps_low
        high = 1.0 + self.clip_eps_high
        sg_raw = log_probs - log_probs.detach()  # (G, T)
        sg_delta = sg_raw.clamp(-_LOG_RATIO_CLAMP, _LOG_RATIO_CLAMP)  # (G, T)
        tok_ratio = seq_ratio.detach().unsqueeze(-1) * torch.exp(sg_delta)  # (G, T)
        clipped = tok_ratio.clamp(low, high)  # (G, T)
        adv_tok = advantages.unsqueeze(-1)  # (G, 1)
        pg_tok = -torch.minimum(tok_ratio * adv_tok, clipped * adv_tok)  # (G, T)
        tok_denom = mask.sum().clamp_min(1.0)  # ()
        pg_loss = (pg_tok * mask).sum() / tok_denom  # ()
        was_clipped = ((tok_ratio < low) | (tok_ratio > high)).to(log_probs)  # (G, T)
        clip_frac = (was_clipped * mask).sum() / tok_denom  # ()
        return pg_loss, clip_frac

    def _kl_penalty(
        self,
        log_probs: Tensor,
        ref_log_probs: Tensor | None,
        mask: Tensor,
    ) -> Tensor:
        """Compute masked unbiased Schulman k3 KL penalty against reference policy."""
        if ref_log_probs is None or self.kl_coeff <= 0.0:
            return log_probs.new_zeros(())  # ()
        delta = (ref_log_probs - log_probs).clamp(-_LOG_RATIO_CLAMP, _LOG_RATIO_CLAMP)  # (G, T)
        kl_tok = torch.exp(delta) - delta - 1.0  # (G, T)
        tok_denom = mask.sum().clamp_min(1.0)  # ()
        return (kl_tok * mask).sum() / tok_denom  # ()

    def _compute_ratios(
        self,
        log_probs: Tensor,
        old_log_probs: Tensor,
        mask: Tensor,
        safe_seq_lens: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Compute clamped per-token ratios and Eq. 7 length-normalized sequence ratio."""
        token_log_ratio = log_probs - old_log_probs  # (G, T)
        clamped_tok = token_log_ratio.clamp(-_LOG_RATIO_CLAMP, _LOG_RATIO_CLAMP)  # (G, T)
        token_ratio = torch.exp(clamped_tok)  # (G, T)
        log_seq_ratio = (token_log_ratio * mask).sum(dim=-1) / safe_seq_lens  # (G,)
        seq_ratio = torch.exp(log_seq_ratio.clamp(-_LOG_RATIO_CLAMP, _LOG_RATIO_CLAMP))  # (G,)
        return token_ratio, seq_ratio

    def forward(
        self,
        log_probs: Tensor,
        old_log_probs: Tensor,
        rewards: Tensor,
        ref_log_probs: Tensor | None = None,
        token_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Compute GSPO loss and ratio diagnostics over a group of ``G`` rollouts."""
        self._validate_inputs(log_probs, old_log_probs, rewards, ref_log_probs, token_mask)
        # Step 1: build valid-token and non-empty-sequence masks.
        mask = (
            torch.ones_like(log_probs) if token_mask is None else token_mask.to(log_probs)
        )  # (G, T)
        seq_lens = mask.sum(dim=-1)  # (G,)
        valid_seq_mask = (seq_lens > 0.0).to(log_probs)  # (G,)
        # Step 2: compute detached group-relative advantages and Eq. 7 ratios.
        advantages = self.compute_advantages(rewards)  # (G,)
        token_ratio, seq_ratio = self._compute_ratios(  # (G, T), (G,)
            log_probs, old_log_probs, mask, seq_lens.clamp_min(1.0)
        )
        # Step 3: compute clipped surrogate loss for the chosen GSPO variant.
        if self.variant == "sequence":
            pg_loss, clip_frac = self._sequence_surrogate(seq_ratio, advantages, valid_seq_mask)
        else:
            pg_loss, clip_frac = self._token_sg_surrogate(log_probs, seq_ratio, advantages, mask)
        # Step 4: add optional Schulman k3 KL penalty and detached ratio diagnostics.
        mean_kl = self._kl_penalty(log_probs, ref_log_probs, mask)  # ()
        return {
            "loss": pg_loss + self.kl_coeff * mean_kl,  # ()
            "kl": mean_kl,  # ()
            "mean_reward": rewards.mean(),  # ()
            "seq_ratios": seq_ratio.detach(),  # (G,)
            "clip_frac": clip_frac.detach(),  # ()
            "token_ratio_std": _masked_std(token_ratio.detach(), mask).detach(),  # ()
            "seq_ratio_std": _masked_std(seq_ratio.detach(), valid_seq_mask).detach(),  # ()
        }
