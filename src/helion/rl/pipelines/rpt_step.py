"""Single-step on-policy GRPO update pipeline for Microsoft Research RPT."""

import torch
import torch.nn as nn
from torch import Tensor
from torch.optim import Optimizer

from helion.rl.algorithms.grpo_loss import GrpoLoss
from helion.rl.config.rpt_config import RptConfig
from helion.rl.policies.dynamic_sampling_filter import DynamicSamplingFilter


def _ensure_batched_logprobs(tensor: Tensor, name: str) -> Tensor:
    """Promote 2D ``(G, T)`` log-prob tensors to 3D ``(1, G, T)``."""
    if tensor.ndim == 2:
        return tensor.unsqueeze(0)
    if tensor.ndim == 3:
        return tensor
    raise ValueError(f"Expected 2D or 3D {name}, got {tuple(tensor.shape)}.")


def _ensure_batched_rewards(tensor: Tensor, name: str) -> Tensor:
    """Promote 1D ``(G,)`` reward tensors to 2D ``(1, G)``."""
    if tensor.ndim == 1:
        return tensor.unsqueeze(0)
    if tensor.ndim == 2:
        return tensor
    raise ValueError(f"Expected 1D or 2D {name}, got {tuple(tensor.shape)}.")


def _masked_mean(values: Tensor, mask: Tensor | None) -> Tensor:
    """Compute scalar mean over unmasked entries."""
    if mask is None:
        return values.mean()
    weight = mask.to(values)
    return (values * weight).sum() / weight.sum().clamp_min(1.0)


def _optional_scalar_mean(tensor: Tensor | None, default: float = 0.0) -> float:
    """Return float mean of an optional tensor, or ``default`` if absent."""
    if tensor is None or tensor.numel() == 0:
        return default
    return float(tensor.float().mean().detach().item())


def _build_telemetry(
    rewards: Tensor,
    lp: Tensor,
    mask: Tensor | None,
    boxed_valid: Tensor | None,
    response_lengths: Tensor | None,
    zero_var_frac: float,
    loss_val: float,
    kl_val: float,
    active_groups: int,
    skipped: bool,
) -> dict[str, float]:
    """Assemble the standard 9-key ``rpt_*`` telemetry dictionary."""
    if response_lengths is not None:
        mean_len = _optional_scalar_mean(response_lengths)
    elif mask is not None:
        mean_len = float(mask.float().sum(dim=-1).mean().detach().item())
    else:
        mean_len = float(lp.shape[-1])
    return {
        "rpt_loss": loss_val,
        "rpt_accuracy": float(rewards.float().mean().detach().item()),
        "rpt_prefix_match_rate": float((rewards > 0.0).float().mean().detach().item()),
        "rpt_boxed_parse_rate": _optional_scalar_mean(boxed_valid, default=0.0),
        "rpt_zero_var_group_frac": zero_var_frac,
        "rpt_response_len_mean": mean_len,
        "rpt_kl": kl_val,
        "rpt_active_groups": float(active_groups),
        "rpt_skipped_step": 1.0 if skipped else 0.0,
    }


def _opt_batched_lp(tensor: Tensor | None, name: str) -> Tensor | None:
    """Optionally promote a 2D log-prob/mask tensor to 3D."""
    return _ensure_batched_logprobs(tensor, name) if tensor is not None else None


class RptStep:
    """Executes one RPT GRPO step with dynamic sampling and optional entropy bonus."""

    def __init__(
        self,
        config: RptConfig,
        model: nn.Module,
        optimizer: Optimizer,
    ) -> None:
        """Bind RPT config, policy model, optimizer, GRPO loss, and dynamic filter."""
        self.config = config
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = GrpoLoss(clip_eps=config.clip_eps, kl_coeff=config.kl_coeff)
        self.dynamic_filter = DynamicSamplingFilter(
            enabled=config.dynamic_sampling_enabled,
            start_step=config.dynamic_sampling_start_step,
        )

    def _compute_active_objective(
        self,
        kept_indices: list[int],
        lp: Tensor,
        old_lp: Tensor,
        rewards: Tensor,
        ref_lp: Tensor | None,
        mask: Tensor | None,
        ent: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        """Average ``GrpoLoss`` and optional entropy bonus across active groups."""
        losses: list[Tensor] = []
        kls: list[Tensor] = []
        for idx in kept_indices:
            ref_i = ref_lp[idx] if ref_lp is not None else None
            mask_i = mask[idx] if mask is not None else None
            out = self.loss_fn(lp[idx], old_lp[idx], rewards[idx], ref_i, mask_i)
            group_loss = out["loss"]
            if ent is not None and self.config.entropy_coeff > 0.0:
                group_loss = group_loss - self.config.entropy_coeff * _masked_mean(ent[idx], mask_i)
            losses.append(group_loss)
            kls.append(out["kl"])
        return torch.stack(losses).mean(), torch.stack(kls).mean()

    def _validate_and_batch(
        self,
        log_probs: Tensor,
        old_log_probs: Tensor,
        group_rewards: Tensor,
        ref_log_probs: Tensor | None,
        token_mask: Tensor | None,
        entropies: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor | None, Tensor | None, Tensor | None]:
        """Promote 2D/1D inputs to batched 3D/2D tensors and validate shapes."""
        lp = _ensure_batched_logprobs(log_probs, "log_probs")
        old_lp = _ensure_batched_logprobs(old_log_probs, "old_log_probs")
        rewards = _ensure_batched_rewards(group_rewards, "group_rewards")
        if lp.shape[:2] != rewards.shape or lp.shape != old_lp.shape:
            raise ValueError(
                f"Shape mismatch: log_probs={tuple(lp.shape)}, "
                f"old_log_probs={tuple(old_lp.shape)}, group_rewards={tuple(rewards.shape)}."
            )
        return (
            lp,
            old_lp,
            rewards,
            _opt_batched_lp(ref_log_probs, "ref_log_probs"),
            _opt_batched_lp(token_mask, "token_mask"),
            _opt_batched_lp(entropies, "entropies"),
        )

    def run_step(
        self,
        step: int,
        log_probs: Tensor,
        old_log_probs: Tensor,
        group_rewards: Tensor,
        ref_log_probs: Tensor | None = None,
        token_mask: Tensor | None = None,
        entropies: Tensor | None = None,
        boxed_valid: Tensor | None = None,
        response_lengths: Tensor | None = None,
    ) -> dict[str, float]:
        """Run one RPT GRPO update step and return full ``rpt_*`` telemetry."""
        lp, old_lp, rewards, ref_lp, mask, ent = self._validate_and_batch(
            log_probs, old_log_probs, group_rewards, ref_log_probs, token_mask, entropies
        )
        filter_info = self.dynamic_filter.filter_groups(rewards, step=step)
        kept = filter_info["kept_indices"]
        zero_var_frac = float(filter_info["zero_var_group_frac"])
        if not kept:
            return _build_telemetry(
                rewards, lp, mask, boxed_valid, response_lengths, zero_var_frac, 0.0, 0.0, 0, True
            )
        self.optimizer.zero_grad(set_to_none=True)
        total_loss, mean_kl = self._compute_active_objective(
            kept, lp, old_lp, rewards, ref_lp, mask, ent
        )
        total_loss.backward()
        if self.config.grad_clip_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip_norm)
        self.optimizer.step()
        return _build_telemetry(
            rewards, lp, mask, boxed_valid, response_lengths, zero_var_frac,
            float(total_loss.detach().item()), float(mean_kl.detach().item()), len(kept), False,
        )
