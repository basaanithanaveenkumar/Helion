"""Single-step GSPO optimization pipeline returning scalar telemetry."""

import torch
import torch.nn as nn
from torch import Tensor
from torch.optim import Optimizer

from helion.rl.algorithms.gspo_loss import GspoLoss
from helion.rl.config.gspo_config import GspoConfig


class GspoStep:
    """Executes one clipped GSPO optimization step and collects telemetry."""

    def __init__(
        self,
        config: GspoConfig,
        model: nn.Module,
        optimizer: Optimizer,
    ) -> None:
        """Bind GSPO config, policy model, optimizer, and loss module."""
        self.config = config
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = GspoLoss(
            clip_eps_low=config.clip_eps_low,
            clip_eps_high=config.clip_eps_high,
            kl_coeff=config.kl_coeff,
            adv_eps=config.adv_eps,
            variant=config.variant,
        )

    def run_step(
        self,
        log_probs: Tensor,
        old_log_probs: Tensor,
        rewards: Tensor,
        ref_log_probs: Tensor | None = None,
        token_mask: Tensor | None = None,
    ) -> dict[str, float]:
        """Run one GSPO update step and return scalar telemetry keys."""
        self.optimizer.zero_grad(set_to_none=True)
        out = self.loss_fn(
            log_probs=log_probs,
            old_log_probs=old_log_probs,
            rewards=rewards,
            ref_log_probs=ref_log_probs,
            token_mask=token_mask,
        )
        out["loss"].backward()
        if self.config.grad_clip_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config.grad_clip_norm,
            )
        self.optimizer.step()
        return {
            "gspo_loss": float(out["loss"].detach().item()),
            "gspo_seq_ratio_mean": float(out["seq_ratios"].mean().item()),
            "gspo_seq_ratio_std": float(out["seq_ratio_std"].item()),
            "gspo_token_ratio_std": float(out["token_ratio_std"].item()),
            "gspo_clip_frac": float(out["clip_frac"].item()),
            "gspo_mean_reward": float(out["mean_reward"].detach().item()),
            "gspo_kl": float(out["kl"].detach().item()),
        }
