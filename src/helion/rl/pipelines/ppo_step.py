"""Multi-epoch Proximal Policy Optimization (PPO) update step with frozen reference."""

from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.optim import Optimizer

from helion.losses.objectives.ppo_loss import PpoLoss
from helion.nn.blocks.heads.value_head import ValueHead
from helion.rl.config.ppo_config import PpoConfig
from helion.rl.policies.rollout_sampler import RolloutSampler

_METRIC_NAMES = (
    "loss",
    "policy_loss",
    "value_loss",
    "entropy",
    "kl",
    "clip_fraction",
)


class PpoStep:
    """Runs ``ppo_epochs`` clipped actor-critic updates over one sampled rollout batch."""

    def __init__(
        self,
        config: PpoConfig,
        model: nn.Module,
        value_head: ValueHead,
        optimizer: Optimizer,
        ref_model: nn.Module | None = None,
        hidden_fn: Callable[[Tensor], Tensor] | None = None,
        device: torch.device | None = None,
    ) -> None:
        """Bind PPO config, actor model, critic head, optimizer, and optional frozen reference."""
        self.config = config
        self.model = model
        self.value_head = value_head
        self.optimizer = optimizer
        self.ref_model = ref_model
        self.hidden_fn = hidden_fn
        self.device = device
        if self.ref_model is not None:
            self.ref_model.eval()
            for param in self.ref_model.parameters():
                param.requires_grad_(False)
        self.loss_fn = PpoLoss(
            clip_eps=config.clip_eps,
            vf_clip_eps=config.vf_clip_eps,
            vf_coeff=config.vf_coeff,
            entropy_coeff=config.entropy_coeff,
            kl_coeff=config.kl_coeff,
            gamma=config.gamma,
            gae_lambda=config.gae_lambda,
        )

    def _forward_actor_critic(self, sequences: Tensor) -> tuple[Tensor, Tensor]:
        """Return ``(logits, values)`` with shapes ``(B, T, V)`` and ``(B, T)``."""
        output: Any = self.model(sequences)
        logits = RolloutSampler.extract_logits(output)  # (B, T, V)
        if self.hidden_fn is not None:
            hidden = self.hidden_fn(sequences)  # (B, T, D)
        elif isinstance(output, dict) and "hidden_states" in output:
            hidden = output["hidden_states"]  # (B, T, D)
        else:
            raise ValueError(
                "PPO critic requires model(sequences) to return 'hidden_states' in its dict "
                "output, or an explicit hidden_fn(sequences) callable."
            )
        values = self.value_head(hidden)  # (B, T)
        return logits, values

    @staticmethod
    def _token_entropy(logits: Tensor) -> Tensor:
        """Compute per-token categorical entropy ``(B, T-1)`` aligned to ``sequences[:, 1:]``."""
        shifted = logits[:, :-1, :].float()  # (B, T-1, V)
        log_probs = F.log_softmax(shifted, dim=-1)  # (B, T-1, V)
        probs = log_probs.exp()  # (B, T-1, V)
        entropy = -(probs * log_probs).sum(dim=-1)  # (B, T-1)
        return entropy

    def _compute_ref_logps(self, sequences: Tensor, response_mask: Tensor) -> Tensor | None:
        """Compute frozen reference response log-probs ``(B, T-1)`` when enabled."""
        if self.ref_model is None or self.config.kl_coeff <= 0.0:
            return None
        with torch.no_grad():
            ref_out = self.ref_model(sequences)
            ref_logits = RolloutSampler.extract_logits(ref_out)  # (B, T, V)
            ref_logps = RolloutSampler.sequence_log_probs(ref_logits, sequences, response_mask)  # (B, T-1)  # noqa: E501
        return ref_logps

    def _build_targets(
        self,
        sequences: Tensor,
        response_mask: Tensor,
        token_rewards: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
        """Compute detached old values, GAE advantages, returns, and optional ref log-probs."""
        with torch.no_grad():
            _, full_old_values = self._forward_actor_critic(sequences)  # (B, T)
            old_values = full_old_values[:, :-1]  # (B, T-1)
            advantages, returns = self.loss_fn.compute_gae(
                rewards=token_rewards,
                values=old_values,
                mask=response_mask,
            )  # (B, T-1), (B, T-1)
        ref_logps = self._compute_ref_logps(sequences, response_mask)
        return old_values.detach(), advantages.detach(), returns.detach(), ref_logps

    def run_step(
        self,
        sequences: Tensor,
        response_mask: Tensor,
        old_log_probs: Tensor,
        token_rewards: Tensor,
    ) -> dict[str, float]:
        """Run ``config.ppo_epochs`` clipped updates and return averaged PPO metrics."""
        if self.device is not None:
            sequences = sequences.to(self.device)
            response_mask = response_mask.to(self.device)
            old_log_probs = old_log_probs.to(self.device)
            token_rewards = token_rewards.to(self.device)
        # Step 1: compute detached baseline values, GAE targets, and reference log-probs.
        self.model.eval()
        self.value_head.eval()
        old_values, advantages, returns, ref_logps = self._build_targets(
            sequences, response_mask, token_rewards
        )
        # Step 2: run multiple PPO optimization epochs on the collected rollout batch.
        self.model.train()
        self.value_head.train()
        totals = {name: 0.0 for name in _METRIC_NAMES}
        params = list(self.model.parameters()) + list(self.value_head.parameters())
        scale = 1.0 / float(self.config.ppo_epochs)
        for _ in range(self.config.ppo_epochs):
            self.optimizer.zero_grad(set_to_none=True)
            logits, full_values = self._forward_actor_critic(sequences)  # (B, T, V), (B, T)
            log_probs = RolloutSampler.sequence_log_probs(logits, sequences, response_mask)  # (B, T-1)  # noqa: E501
            values = full_values[:, :-1]  # (B, T-1)
            entropy = self._token_entropy(logits)  # (B, T-1)
            out = self.loss_fn(
                log_probs=log_probs,
                old_log_probs=old_log_probs.detach(),
                values=values,
                old_values=old_values,
                advantages=advantages,
                returns=returns,
                mask=response_mask,
                ref_log_probs=ref_logps,
                entropy=entropy,
            )
            out["loss"].backward()
            if self.config.grad_clip_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(params, self.config.grad_clip_norm)
            self.optimizer.step()
            for name in _METRIC_NAMES:
                totals[name] += float(out[name].detach().item()) * scale
        valid_count = response_mask.sum().clamp_min(1.0)
        totals["mean_reward"] = float((token_rewards.sum(dim=-1)).mean().detach().item())
        _ = valid_count
        return totals
