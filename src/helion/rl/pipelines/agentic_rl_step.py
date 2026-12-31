"""Single-step Search-R1 multi-turn agentic RL optimization orchestrator."""

from typing import Any

import torch
import torch.nn as nn
from torch import Tensor
from torch.optim import Optimizer

from helion.rl.algorithms.agentic_loss import AgenticLoss
from helion.rl.config.agentic_rl_config import AgenticRlConfig


class AgenticRlStep:
    """Runs one observation-masked multi-turn agentic RL optimization step."""

    def __init__(
        self,
        config: AgenticRlConfig,
        model: nn.Module,
        optimizer: Optimizer,
    ) -> None:
        """Bind config, policy model, optimizer, and internal ``AgenticLoss``."""
        self.config = config
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = AgenticLoss(
            clip_eps_low=config.clip_eps_low,
            clip_eps_high=config.clip_eps_high,
            kl_coeff=config.kl_coeff,
            adv_eps=config.adv_eps,
        )

    def _summarize_rollouts(
        self,
        rollout_stats: list[dict[str, Any]] | None,
        loss_mask: Tensor,
    ) -> tuple[float, float, float]:
        """Compute ``(turns_mean, obs_masked_frac, tool_call_rate)`` from rollouts."""
        if not rollout_stats:
            masked_frac = float((loss_mask == 0).float().mean().item())
            return 0.0, masked_frac, 0.0
        n = float(len(rollout_stats))
        turns_mean = sum(float(ep.get("num_turns", 0)) for ep in rollout_stats) / n
        obs_frac = sum(float(ep.get("obs_masked_frac", 0.0)) for ep in rollout_stats) / n
        tool_rate = sum(1.0 if ep.get("tool_calls", 0) > 0 else 0.0 for ep in rollout_stats) / n
        return turns_mean, obs_frac, tool_rate

    def run_step(
        self,
        log_probs: Tensor,
        old_log_probs: Tensor,
        rewards: Tensor,
        loss_mask: Tensor,
        ref_log_probs: Tensor | None = None,
        rollout_stats: list[dict[str, Any]] | None = None,
    ) -> dict[str, float]:
        """Compute masked loss, step optimizer, and return telemetry dict."""
        self.optimizer.zero_grad(set_to_none=True)
        out = self.loss_fn(
            log_probs=log_probs,
            old_log_probs=old_log_probs,
            rewards=rewards,
            loss_mask=loss_mask,
            ref_log_probs=ref_log_probs,
        )
        out["loss"].backward()
        if self.config.grad_clip_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip_norm)
        self.optimizer.step()

        turns_mean, obs_frac, tool_rate = self._summarize_rollouts(rollout_stats, loss_mask)
        return {
            "agentic_loss": float(out["loss"].detach().item()),
            "agentic_success_rate": float(out["mean_reward"].detach().item()),
            "agentic_turns_mean": turns_mean,
            "agentic_obs_masked_frac": obs_frac,
            "agentic_tool_call_rate": tool_rate,
            "agentic_kl": float(out["kl"].detach().item()),
        }
