"""Single-step LoopRPT latent RL pipeline (arXiv:2603.19714)."""

from collections.abc import Callable
from typing import Literal

import torch
import torch.nn as nn
from torch import Tensor
from torch.optim import Optimizer

from helion.losses.regularizers.exit_gate_kl_loss import ExitGateKlLoss
from helion.rl.algorithms.loop_rpt_loss import LoopRptLoss
from helion.rl.config.loop_rpt_config import LoopRptConfig
from helion.rl.policies.latent_ema_teacher import LatentEmaTeacher
from helion.rl.policies.latent_noise_explorer import LatentNoiseExplorer


class LoopRptStep:
    """Orchestrates EMA baseline, Gaussian latent rollouts, info-gain reward, and exit KL."""

    def __init__(
        self,
        config: LoopRptConfig,
        model: nn.Module,
        optimizer: Optimizer,
    ) -> None:
        """Bind LoopRPT config, policy model, optimizer, explorer, EMA teacher, and losses."""
        self.config = config
        self.model = model
        self.optimizer = optimizer
        self.explorer = LatentNoiseExplorer(
            group_size=config.group_size,
            noise_std=config.noise_std,
            seed=config.seed,
        )
        self.ema_teacher = LatentEmaTeacher(tau=config.ema_tau)
        self.loss_fn = LoopRptLoss(
            clip_eps_low=config.clip_eps_low,
            clip_eps_high=config.clip_eps_high,
            exit_entropy_coeff=config.exit_entropy_coeff,
        )

    def _rollout_trajectories(
        self,
        perturbed: Tensor,
        score_latent: Callable[[nn.Module, Tensor], tuple[Tensor, Tensor | None]],
    ) -> tuple[Tensor, Tensor | None]:
        """Score each perturbed latent trajectory and stack evidence and exit probs."""
        evidences: list[Tensor] = []
        exits: list[Tensor] = []
        for idx in range(perturbed.shape[0]):
            ev_i, ex_i = score_latent(self.model, perturbed[idx])
            evidences.append(ev_i)
            if ex_i is not None:
                exits.append(ex_i)
        reasoned = torch.stack(evidences, dim=0)  # (G, ...)
        exit_probs = torch.stack(exits, dim=0) if len(exits) == perturbed.shape[0] else None
        return reasoned, exit_probs

    def _apply_exit_kl(
        self,
        exit_probs: Tensor | None,
        exit_prior_type: Literal["uniform", "geometric"],
    ) -> tuple[Tensor | None, float, float]:
        """Compute optional exit-gate KL penalty and telemetry."""
        if exit_probs is None or self.config.exit_kl_beta <= 0.0:
            return None, 0.0, 0.0
        kl_mod = ExitGateKlLoss(beta=self.config.exit_kl_beta, prior_type=exit_prior_type)
        flat_exits = exit_probs.reshape(-1, exit_probs.shape[-2], exit_probs.shape[-1])
        kl_out = kl_mod(flat_exits)
        return (
            kl_out["loss"],
            float(kl_out["raw_kl"].detach().item()),
            float(kl_out["expected_loops"].detach().item()),
        )

    def run_step(
        self,
        get_latent: Callable[[nn.Module], Tensor],
        score_latent: Callable[[nn.Module, Tensor], tuple[Tensor, Tensor | None]],
        exit_prior_type: Literal["uniform", "geometric"] = "uniform",
    ) -> dict[str, float]:
        """Execute one latent RL step, update optimizer and EMA teacher, return telemetry."""
        if not self.ema_teacher.is_initialized:
            self.ema_teacher.sync_from(self.model)
        baseline_ev = self.ema_teacher.compute_log_evidence(
            lambda m: score_latent(m, get_latent(m))[0]
        )  # (B, T) or (B,)
        mean_latent = get_latent(self.model)  # (B, T, D)
        perturbed, _ = self.explorer.sample(mean_latent.detach())  # (G, B, T, D)
        old_lp = self.explorer.log_prob(perturbed, mean_latent.detach())  # (G, B, T)
        new_lp = self.explorer.log_prob(perturbed, mean_latent)  # (G, B, T)
        reasoned_ev, exit_probs = self._rollout_trajectories(perturbed, score_latent)
        rewards = reasoned_ev.detach() - baseline_ev.unsqueeze(0).detach()  # (G, ...)
        out = self.loss_fn(new_lp, old_lp, rewards, exit_probs=exit_probs)
        kl_loss, kl_val, exp_loops = self._apply_exit_kl(exit_probs, exit_prior_type)
        total_loss = out["loss"] if kl_loss is None else out["loss"] + kl_loss  # ()
        self.optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        if self.config.grad_clip_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip_norm)
        self.optimizer.step()
        self.ema_teacher.sync_from(self.model)
        return {
            "loop_rpt_loss": float(total_loss.detach().item()),
            "loop_rpt_info_gain_mean": float(rewards.mean().item()),
            "loop_rpt_exit_entropy": float(out["exit_entropy"].detach().item()),
            "loop_rpt_exit_kl": kl_val,
            "loop_rpt_expected_loops": exp_loops,
            "loop_rpt_positive_gain_rate": float((rewards > 0).float().mean().item()),
        }
