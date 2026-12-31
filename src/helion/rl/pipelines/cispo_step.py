"""Single-step CISPO pipeline orchestrating optimization and diagnostic telemetry."""

import torch
import torch.nn as nn
from torch import Tensor
from torch.optim import Optimizer

from helion.rl.algorithms.cispo_loss import CispoLoss
from helion.rl.config.cispo_config import CispoConfig


class CispoStep:
    """Executes one MiniMax-M1 CISPO update step and returns scalar telemetry."""

    def __init__(
        self,
        config: CispoConfig,
        model: nn.Module,
        optimizer: Optimizer,
    ) -> None:
        """Bind CISPO config, policy model, optimizer, and ``CispoLoss``."""
        self.config = config
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = CispoLoss(
            clip_eps_low=config.clip_eps_low,
            clip_eps_high=config.clip_eps_high,
            kl_coeff=config.kl_coeff,
            adv_eps=config.adv_eps,
        )

    def run_step(
        self,
        log_probs: Tensor,
        old_log_probs: Tensor,
        rewards: Tensor,
        ref_log_probs: Tensor | None = None,
        token_mask: Tensor | None = None,
    ) -> dict[str, float]:
        """Run one CISPO optimization step and return ``cispo_*`` telemetry scalars."""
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
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip_norm)
        self.optimizer.step()
        return {
            "cispo_loss": float(out["loss"].detach().item()),
            "cispo_kl": float(out["kl"].detach().item()),
            "cispo_mean_reward": float(out["mean_reward"].detach().item()),
            "cispo_clipped_token_frac": float(out["clipped_token_frac"].detach().item()),
            "cispo_exploration_grad_alive_frac": float(
                out["exploration_grad_alive_frac"].detach().item()
            ),
            "cispo_mean_ratio": float(out["mean_ratio"].detach().item()),
        }
