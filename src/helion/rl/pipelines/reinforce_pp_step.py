"""Single-step RL pipeline dispatching between REINFORCE++ and RLOO objectives."""

from typing import Any

import torch
import torch.nn as nn
from torch import Tensor
from torch.optim import Optimizer

from helion.rl.algorithms.reinforce_pp_loss import ReinforcePpLoss
from helion.rl.algorithms.rloo_loss import RlooLoss
from helion.rl.config.reinforce_pp_config import ReinforcePpConfig


class ReinforcePpStep:
    """Executes one REINFORCE++ or RLOO optimization step and emits diagnostic telemetry."""

    def __init__(
        self,
        config: ReinforcePpConfig,
        model: nn.Module,
        optimizer: Optimizer,
    ) -> None:
        """Bind validated config, policy model, optimizer, and the selected loss objective."""
        self.config = config
        self.model = model
        self.optimizer = optimizer
        self.loss_fn: ReinforcePpLoss | RlooLoss
        if config.mode == "reinforce_pp":
            self.loss_fn = ReinforcePpLoss(
                clip_eps=config.clip_eps,
                kl_coeff=config.kl_coeff,
                global_adv_norm=config.global_adv_norm,
                reward_clip=config.reward_clip,
                adv_eps=config.adv_eps,
            )
        else:
            self.loss_fn = RlooLoss(
                group_size=config.group_size,
                kl_coeff=config.kl_coeff,
                reward_clip=config.reward_clip,
            )

    def _compute_loss(
        self,
        log_probs: Tensor,
        old_log_probs: Tensor | None,
        rewards: Tensor,
        ref_log_probs: Tensor | None,
        token_mask: Tensor | None,
    ) -> tuple[dict[str, Tensor], float, float]:
        """Dispatch to REINFORCE++ or RLOO and return ``(outputs, adv_std, clip_frac)``."""
        if isinstance(self.loss_fn, ReinforcePpLoss):
            if old_log_probs is None:
                raise ValueError("old_log_probs is required when mode='reinforce_pp'.")
            out = self.loss_fn(log_probs, old_log_probs, rewards, ref_log_probs, token_mask)
            adv_std = float(out["adv_std"].detach().item())
            clip_frac = float(out["clip_frac"].detach().item())
            return out, adv_std, clip_frac
        out = self.loss_fn(log_probs, rewards, ref_log_probs, token_mask)
        return out, float(out["advantage_std"].detach().item()), 0.0

    def run_step(
        self,
        log_probs: Tensor,
        old_log_probs: Tensor | None,
        rewards: Tensor,
        ref_log_probs: Tensor | None = None,
        token_mask: Tensor | None = None,
    ) -> dict[str, Any]:
        """Run one REINFORCE++ or RLOO update step and return telemetry dictionary."""
        self.optimizer.zero_grad(set_to_none=True)
        out, adv_std, clip_frac = self._compute_loss(
            log_probs, old_log_probs, rewards, ref_log_probs, token_mask
        )
        out["loss"].backward()
        if self.config.grad_clip_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip_norm)
        self.optimizer.step()
        return {
            "reinforce_loss": float(out["loss"].detach().item()),
            "reinforce_kl": float(out["kl"].detach().item()),
            "reinforce_mean_reward": float(out["mean_reward"].detach().item()),
            "reinforce_adv_std": adv_std,
            "reinforce_clip_frac": clip_frac,
            "reinforce_mode": self.config.mode,
        }
