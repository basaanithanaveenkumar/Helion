"""Single-step RLVR/GRPO pipeline orchestrating Dory2.0 loop split and curriculum."""

import torch
import torch.nn as nn
from torch import Tensor
from torch.optim import Optimizer

from helion.rl.algorithms.grpo_loss import GrpoLoss
from helion.rl.config.grpo_config import GrpoConfig
from helion.rl.policies.difficulty_curriculum import DifficultyCurriculum
from helion.rl.policies.loop_split_sampler import LoopSplitSampler


class RlvrStep:
    """Executes one GRPO update step with loop-count sampling and curriculum tracking."""

    def __init__(
        self,
        config: GrpoConfig,
        model: nn.Module,
        optimizer: Optimizer,
    ) -> None:
        """Bind GRPO config, policy model, optimizer, loop sampler, and curriculum."""
        self.config = config
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = GrpoLoss(
            clip_eps=config.clip_eps,
            kl_coeff=config.kl_coeff,
            adv_eps=config.adv_eps,
        )
        self.loop_sampler = LoopSplitSampler(config.loop_split_weights, seed=config.seed)
        self.curriculum = (
            DifficultyCurriculum(
                min_rate=config.difficulty_min,
                max_rate=config.difficulty_max,
                ema_alpha=config.difficulty_ema_alpha,
            )
            if config.curriculum_enabled
            else None
        )

    def run_step(
        self,
        prompt_id: str,
        log_probs: Tensor,
        old_log_probs: Tensor,
        rewards: Tensor,
        ref_log_probs: Tensor | None = None,
        token_mask: Tensor | None = None,
    ) -> dict[str, float]:
        """Run one clipped GRPO optimization step and update difficulty curriculum."""
        active_loops = self.loop_sampler.sample()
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

        mean_reward = float(out["mean_reward"].detach().item())
        ema_rate = mean_reward
        if self.curriculum is not None:
            ema_rate = self.curriculum.update(prompt_id, mean_reward)
        return {
            "loss": float(out["loss"].detach().item()),
            "kl": float(out["kl"].detach().item()),
            "mean_reward": mean_reward,
            "ema_pass_rate": ema_rate,
            "active_loops": float(active_loops),
        }
