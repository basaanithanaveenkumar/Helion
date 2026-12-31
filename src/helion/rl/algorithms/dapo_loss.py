"""DAPO decoupled-clip and token-level policy gradient loss."""

import math

import torch
import torch.nn as nn
from torch import Tensor


class DapoLoss(nn.Module):
    """Computes DAPO surrogate loss with Clip-Higher and token-level averaging."""

    def __init__(
        self,
        clip_eps_low: float = 0.2,
        clip_eps_high: float = 0.28,
        kl_coeff: float = 0.0,
        adv_eps: float = 1e-6,
        token_level_loss: bool = True,
    ) -> None:
        """Initialize decoupled clip bounds, KL coefficient, and loss mode."""
        super().__init__()
        self._validate_scalar("clip_eps_low", clip_eps_low, low=0.0, high=1.0, inclusive_low=False)
        self._validate_scalar("clip_eps_high", clip_eps_high, low=0.0, inclusive_low=False)
        self._validate_scalar("kl_coeff", kl_coeff, low=0.0, inclusive_low=True)
        self._validate_scalar("adv_eps", adv_eps, low=0.0, inclusive_low=False)
        self.clip_eps_low = float(clip_eps_low)
        self.clip_eps_high = float(clip_eps_high)
        self.kl_coeff = float(kl_coeff)
        self.adv_eps = float(adv_eps)
        self.token_level_loss = bool(token_level_loss)

    @staticmethod
    def _validate_scalar(
        name: str,
        value: float,
        low: float,
        high: float | None = None,
        inclusive_low: bool = False,
    ) -> None:
        """Reject booleans, non-finite values, and out-of-range numeric arguments."""
        if isinstance(value, bool) or not math.isfinite(float(value)):
            raise ValueError(f"{name} must be a finite number (not bool), got {value!r}.")
        val = float(value)
        if (val < low) if inclusive_low else (val <= low):
            op = ">=" if inclusive_low else ">"
            raise ValueError(f"{name} must be {op} {low}, got {value!r}.")
        if high is not None and val >= high:
            raise ValueError(f"{name} must be < {high}, got {value!r}.")

    def compute_advantages(self, rewards: Tensor) -> Tensor:
        """Normalize scalar rewards within each group: ``(r - mean) / (std + eps)``."""
        if rewards.ndim not in (1, 2):
            raise ValueError(f"Expected 1D (G,) or 2D (N, G) rewards, got {tuple(rewards.shape)}.")
        mean = rewards.mean(dim=-1, keepdim=True)  # (..., 1)
        std = rewards.std(dim=-1, unbiased=False, keepdim=True)  # (..., 1)
        return (rewards - mean) / (std + self.adv_eps)  # (..., G)

    def _validate_inputs(
        self,
        log_probs: Tensor,
        old_log_probs: Tensor,
        rewards: Tensor,
        ref_log_probs: Tensor | None,
        token_mask: Tensor | None,
    ) -> None:
        """Validate tensor ranks and shape compatibility across all inputs."""
        if log_probs.shape != old_log_probs.shape:
            raise ValueError(
                f"Shape mismatch: log_probs={tuple(log_probs.shape)}, "
                f"old_log_probs={tuple(old_log_probs.shape)}."
            )
        if log_probs.ndim not in (2, 3):
            raise ValueError(
                f"Expected 2D (G, T) or 3D (N, G, T) log_probs, got {tuple(log_probs.shape)}."
            )
        if rewards.shape != log_probs.shape[:-1]:
            raise ValueError(
                f"rewards shape {tuple(rewards.shape)} must match "
                f"log_probs batch dims {tuple(log_probs.shape[:-1])}."
            )
        if ref_log_probs is not None and ref_log_probs.shape != log_probs.shape:
            raise ValueError(
                f"ref_log_probs shape {tuple(ref_log_probs.shape)} must match "
                f"log_probs {tuple(log_probs.shape)}."
            )
        if token_mask is not None and token_mask.shape != log_probs.shape:
            raise ValueError(
                f"token_mask shape {tuple(token_mask.shape)} must match "
                f"log_probs {tuple(log_probs.shape)}."
            )

    def _compute_kl(self, log_probs: Tensor, ref_log_probs: Tensor | None) -> Tensor:
        """Compute unbiased Schulman k3 KL penalty when reference log-probs are active."""
        if ref_log_probs is None or self.kl_coeff <= 0.0:
            return torch.zeros_like(log_probs)  # (..., T)
        delta = (ref_log_probs - log_probs).clamp(-10.0, 10.0)  # (..., T)
        return torch.exp(delta) - delta - 1.0  # (..., T)

    def _reduce_losses(
        self,
        per_token: Tensor,
        kl: Tensor,
        ratio: Tensor,
        low_clipped: Tensor,
        high_clipped: Tensor,
        token_mask: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Aggregate per-token tensors using token-level (Eq. 8) or sequence-level mean."""
        if token_mask is None:
            return (
                per_token.mean(),
                kl.mean(),
                ratio.mean(),
                low_clipped.mean(),
                high_clipped.mean(),
            )
        mask = token_mask.to(per_token)  # (..., T)
        total_tokens = mask.sum().clamp_min(1.0)  # ()
        if self.token_level_loss:
            loss = (per_token * mask).sum() / total_tokens  # ()
        else:
            seq_tokens = mask.sum(dim=-1).clamp_min(1.0)  # (...)
            seq_loss = (per_token * mask).sum(dim=-1) / seq_tokens  # (...)
            loss = seq_loss.mean()  # ()
        mean_kl = (kl * mask).sum() / total_tokens  # ()
        mean_ratio = (ratio * mask).sum() / total_tokens  # ()
        clip_low_frac = (low_clipped * mask).sum() / total_tokens  # ()
        clip_high_frac = (high_clipped * mask).sum() / total_tokens  # ()
        return loss, mean_kl, mean_ratio, clip_low_frac, clip_high_frac

    def forward(
        self,
        log_probs: Tensor,
        old_log_probs: Tensor,
        rewards: Tensor,
        ref_log_probs: Tensor | None = None,
        token_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Compute DAPO loss over ``(N, G, T)`` or ``(G, T)`` rollout batches."""
        self._validate_inputs(log_probs, old_log_probs, rewards, ref_log_probs, token_mask)
        # Step 1: compute detached group-relative advantages.
        advantages = self.compute_advantages(rewards).detach().unsqueeze(-1)  # (..., 1)
        # Step 2: compute decoupled Clip-Higher policy ratio surrogate.
        log_ratio = log_probs - old_log_probs  # (..., T)
        ratio = torch.exp(log_ratio.clamp(-10.0, 10.0))  # (..., T)
        low_bound, high_bound = 1.0 - self.clip_eps_low, 1.0 + self.clip_eps_high
        clipped = ratio.clamp(low_bound, high_bound)  # (..., T)
        pg_loss = -torch.minimum(ratio * advantages, clipped * advantages)  # (..., T)
        # Step 3: track asymmetric clipping activity and optional k3 KL penalty.
        low_clipped = (ratio < low_bound).to(pg_loss.dtype)  # (..., T)
        high_clipped = (ratio > high_bound).to(pg_loss.dtype)  # (..., T)
        kl = self._compute_kl(log_probs, ref_log_probs)  # (..., T)
        per_token = pg_loss + self.kl_coeff * kl  # (..., T)
        # Step 4: reduce over valid tokens (token-level Eq. 8 or sequence-level ablation).
        loss, mean_kl, mean_ratio, clip_low, clip_high = self._reduce_losses(
            per_token, kl, ratio, low_clipped, high_clipped, token_mask
        )  # () scalars
        return {
            "loss": loss, "kl": mean_kl, "mean_reward": rewards.mean(),
            "clip_low_frac": clip_low, "clip_high_frac": clip_high, "mean_ratio": mean_ratio,
        }
