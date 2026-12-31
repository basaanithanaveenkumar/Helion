"""Parallel same-snapshot RL + NTP excursion step (arXiv:2606.04272)."""

import math
from collections.abc import Callable

import torch
import torch.nn as nn
from torch import Tensor
from torch.optim import Optimizer

from helion.rl.config.rl_excursion_config import RlExcursionConfig


class ParallelExcursionStep:
    """Computes RL and NTP gradients at the exact same snapshot ``theta_t`` and averages them."""

    def __init__(
        self,
        config: RlExcursionConfig,
        model: nn.Module,
        optimizer: Optimizer,
    ) -> None:
        """Bind excursion config, policy model, and optimizer."""
        self.config = config
        self.model = model
        self.optimizer = optimizer

    def _effective_weights(self) -> tuple[float, float]:
        """Return ``(w_rl, w_ntp)``, normalized to sum to 1 when configured."""
        w_rl = float(self.config.rl_weight)
        w_ntp = float(self.config.ntp_weight)
        if self.config.normalize_weights:
            total = w_rl + w_ntp
            return w_rl / total, w_ntp / total
        return w_rl, w_ntp

    def _stash_grads(self) -> dict[nn.Parameter, Tensor]:
        """Clone detached gradients for all parameters touched by the current backward pass."""
        stashed: dict[nn.Parameter, Tensor] = {}
        for param in self.model.parameters():
            if param.grad is not None:
                stashed[param] = param.grad.detach().clone()
        return stashed

    def _combine_grads(
        self,
        rl_grads: dict[nn.Parameter, Tensor],
        w_rl: float,
        w_ntp: float,
    ) -> float:
        """Write ``w_rl * g_rl + w_ntp * g_ntp`` into ``param.grad`` and return cosine sim."""
        dot = 0.0
        norm_rl_sq = 0.0
        norm_ntp_sq = 0.0
        for param in self.model.parameters():
            g_rl = rl_grads.get(param)
            g_ntp = param.grad
            if g_rl is None and g_ntp is None:
                continue
            if g_rl is not None and g_ntp is not None:
                g_rl_f = g_rl.float()
                g_ntp_f = g_ntp.detach().float()
                dot += float((g_rl_f * g_ntp_f).sum().item())
                norm_rl_sq += float((g_rl_f * g_rl_f).sum().item())
                norm_ntp_sq += float((g_ntp_f * g_ntp_f).sum().item())
                param.grad = w_rl * g_rl + w_ntp * g_ntp.detach()
            elif g_rl is not None:
                g_rl_f = g_rl.float()
                norm_rl_sq += float((g_rl_f * g_rl_f).sum().item())
                param.grad = w_rl * g_rl
            else:
                assert g_ntp is not None
                g_ntp_f = g_ntp.detach().float()
                norm_ntp_sq += float((g_ntp_f * g_ntp_f).sum().item())
                param.grad = w_ntp * g_ntp.detach()
        denom = math.sqrt(norm_rl_sq * norm_ntp_sq)
        return dot / denom if denom > 0.0 else 0.0

    def _finish_step(self) -> None:
        """Optionally clip gradient norm and perform the single optimizer step."""
        if self.config.grad_clip_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip_norm)
        self.optimizer.step()

    def _run_ntp_only(self, ntp_loss_fn: Callable[[], Tensor]) -> dict[str, float]:
        """Execute an NTP-only update when outside the excursion interval."""
        self.optimizer.zero_grad(set_to_none=True)
        ntp_loss = ntp_loss_fn()
        ntp_loss.backward()
        self._finish_step()
        ntp_val = float(ntp_loss.detach().item())
        return {
            "rl_loss": 0.0,
            "ntp_loss": ntp_val,
            "combined_loss": ntp_val,
            "excursion_grad_cosine": 0.0,
            "excursion_active": 0.0,
        }

    def run_step(
        self,
        rl_loss_fn: Callable[[], Tensor],
        ntp_loss_fn: Callable[[], Tensor],
        step_idx: int = 0,
    ) -> dict[str, float]:
        """Run parallel RL + NTP excursion step (or NTP-only off-schedule) and step once."""
        if step_idx % self.config.excursion_every_n_steps != 0:
            return self._run_ntp_only(ntp_loss_fn)
        w_rl, w_ntp = self._effective_weights()
        # Branch 1: evaluate RL loss and stash gradients at theta_t without stepping.
        self.optimizer.zero_grad(set_to_none=True)
        rl_loss = rl_loss_fn()
        rl_loss.backward()
        rl_grads = self._stash_grads()
        # Branch 2: evaluate NTP loss at the exact same parameter snapshot theta_t.
        self.optimizer.zero_grad(set_to_none=True)
        ntp_loss = ntp_loss_fn()
        ntp_loss.backward()
        # Combine parallel gradients, clip, and take one optimizer step.
        cosine = self._combine_grads(rl_grads, w_rl, w_ntp)
        self._finish_step()
        rl_val = float(rl_loss.detach().item())
        ntp_val = float(ntp_loss.detach().item())
        return {
            "rl_loss": rl_val,
            "ntp_loss": ntp_val,
            "combined_loss": w_rl * rl_val + w_ntp * ntp_val,
            "excursion_grad_cosine": cosine,
            "excursion_active": 1.0,
        }
