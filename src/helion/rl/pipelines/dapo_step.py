"""Single-step DAPO post-training pipeline orchestrating shaping, sampling, and loss."""

import torch
import torch.nn as nn
from loguru import logger
from torch import Tensor
from torch.optim import Optimizer

from helion.rl.algorithms.dapo_loss import DapoLoss
from helion.rl.config.dapo_config import DapoConfig
from helion.rl.policies.dapo_dynamic_sampler import DapoDynamicSampler
from helion.rl.rewards.overlong_reward_shaper import OverlongRewardShaper


def _skipped_telemetry(
    mean_reward: float,
    zero_var_frac: float,
    penalty_mean: float,
) -> dict[str, float]:
    """Build telemetry dict for a safely skipped zero-variance step."""
    return {
        "dapo_loss": 0.0,
        "dapo_mean_reward": mean_reward,
        "dapo_kl": 0.0,
        "dapo_clip_low_frac": 0.0,
        "dapo_clip_high_frac": 0.0,
        "dapo_zero_var_frac": zero_var_frac,
        "dapo_overlong_penalty_mean": penalty_mean,
        "dapo_kept_groups": 0.0,
        "dapo_skipped_step": 1.0,
    }


def _active_telemetry(
    out: dict[str, Tensor],
    zero_var_frac: float,
    penalty_mean: float,
    kept_groups: int,
) -> dict[str, float]:
    """Convert DAPO loss tensors into a flat telemetry dictionary."""
    return {
        "dapo_loss": float(out["loss"].detach().item()),
        "dapo_mean_reward": float(out["mean_reward"].detach().item()),
        "dapo_kl": float(out["kl"].detach().item()),
        "dapo_clip_low_frac": float(out["clip_low_frac"].detach().item()),
        "dapo_clip_high_frac": float(out["clip_high_frac"].detach().item()),
        "dapo_zero_var_frac": zero_var_frac,
        "dapo_overlong_penalty_mean": penalty_mean,
        "dapo_kept_groups": float(kept_groups),
        "dapo_skipped_step": 0.0,
    }


class DapoStep:
    """Executes one DAPO update step with soft overlong shaping and dynamic sampling."""

    def __init__(
        self,
        config: DapoConfig,
        model: nn.Module,
        optimizer: Optimizer,
    ) -> None:
        """Bind DAPO config, policy model, optimizer, shaper, sampler, and loss."""
        self.config = config
        self.model = model
        self.optimizer = optimizer
        self.shaper = OverlongRewardShaper(
            max_len=config.overlong_max_len,
            buffer_len=config.overlong_buffer_len,
            penalty_factor=config.overlong_penalty_factor,
        )
        self.sampler = DapoDynamicSampler(eps=config.adv_eps)
        self.loss_fn = DapoLoss(
            clip_eps_low=config.clip_eps_low,
            clip_eps_high=config.clip_eps_high,
            kl_coeff=config.kl_coeff,
            adv_eps=config.adv_eps,
            token_level_loss=config.token_level_loss,
        )

    def _select_groups(
        self,
        log_probs: Tensor,
        old_log_probs: Tensor,
        shaped_rewards: Tensor,
        ref_log_probs: Tensor | None,
        token_mask: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor | None, Tensor | None, float]:
        """Optionally filter zero-variance groups via dynamic sampling."""
        if not self.config.dynamic_sampling:
            return log_probs, old_log_probs, shaped_rewards, ref_log_probs, token_mask, 0.0
        filt = self.sampler.filter_groups(shaped_rewards)
        kept = filt["kept_indices"]
        assert isinstance(kept, Tensor)
        zero_var_frac = float(filt["zero_var_frac"])  # type: ignore[arg-type]
        ref_kept = ref_log_probs[kept] if ref_log_probs is not None else None
        mask_kept = token_mask[kept] if token_mask is not None else None
        return (
            log_probs[kept],
            old_log_probs[kept],
            shaped_rewards[kept],
            ref_kept,
            mask_kept,
            zero_var_frac,
        )

    @staticmethod
    def _validate_step_inputs(
        log_probs: Tensor,
        old_log_probs: Tensor,
        rewards: Tensor,
    ) -> None:
        """Validate batch ranks and shape compatibility before shaping/sampling."""
        if rewards.ndim != 2:
            raise ValueError(f"Expected 2D rewards (N, G), got shape {tuple(rewards.shape)}.")
        if log_probs.shape != old_log_probs.shape or rewards.shape != log_probs.shape[:-1]:
            raise ValueError(
                f"Shape mismatch: log_probs={tuple(log_probs.shape)}, "
                f"old_log_probs={tuple(old_log_probs.shape)}, rewards={tuple(rewards.shape)}."
            )

    def run_step(
        self,
        log_probs: Tensor,
        old_log_probs: Tensor,
        rewards: Tensor,
        lengths: Tensor,
        ref_log_probs: Tensor | None = None,
        token_mask: Tensor | None = None,
    ) -> dict[str, float]:
        """Run one DAPO optimization step over ``(N, G, T)`` rollout batches."""
        self._validate_step_inputs(log_probs, old_log_probs, rewards)
        # Step 1: apply soft overlong reward shaping (Eq. 13).
        shaped = self.shaper.shape(rewards=rewards, lengths=lengths)
        shaped_rewards = shaped["shaped_rewards"]
        penalty_mean = float(shaped["overlong_penalties"].detach().mean().item())
        # Step 2: filter zero-variance groups when dynamic sampling is enabled.
        lp, old_lp, rew, ref_lp, mask, zero_var_frac = self._select_groups(
            log_probs, old_log_probs, shaped_rewards, ref_log_probs, token_mask
        )
        kept_groups = int(rew.shape[0])
        if kept_groups == 0:
            logger.debug("DAPO skipped step: zero prompt groups survived dynamic sampling.")
            mean_reward = float(shaped_rewards.detach().mean().item())
            return _skipped_telemetry(mean_reward, zero_var_frac, penalty_mean)
        # Step 3: compute DAPO loss, backpropagate, clip grads, and update policy.
        self.optimizer.zero_grad(set_to_none=True)
        out = self.loss_fn(lp, old_lp, rew, ref_log_probs=ref_lp, token_mask=mask)
        out["loss"].backward()
        if self.config.grad_clip_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip_norm)
        self.optimizer.step()
        return _active_telemetry(out, zero_var_frac, penalty_mean, kept_groups)
