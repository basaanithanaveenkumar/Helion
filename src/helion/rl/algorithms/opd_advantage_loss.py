"""On-Policy Distillation (OPD / GKD) token-level advantage and divergence losses."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from helion.rl.config.opd_config import OpdMode


def _safe_kl_from_log_probs(probs: Tensor, log_p: Tensor, log_q: Tensor) -> Tensor:
    """Compute ``sum(p * (log p - log q))`` over vocab dim without NaN/Inf gradients."""
    positive = probs > 0  # (B, T, V)
    zeros = log_p.new_zeros(())  # ()
    safe_lp = torch.where(positive, log_p, zeros)  # (B, T, V)
    safe_lq = torch.where(positive, log_q, zeros)  # (B, T, V)
    diff = safe_lp - safe_lq  # (B, T, V)
    weighted = probs * diff  # (B, T, V)
    return weighted.sum(dim=-1)  # (B, T)


def _masked_mean(values: Tensor, token_mask: Tensor | None) -> Tensor:
    """Average ``values`` across valid positions with a safe zero-denominator fallback."""
    if token_mask is None:
        return values.mean()  # ()
    if token_mask.shape != values.shape:
        raise ValueError(
            f"token_mask shape {tuple(token_mask.shape)} != values shape {tuple(values.shape)}."
        )
    mask = token_mask.to(dtype=values.dtype, device=values.device)  # (B, T)
    denom = mask.sum()  # ()
    safe_denom = denom.clamp_min(1.0)  # ()
    return torch.where(denom > 0, (values * mask).sum() / safe_denom, values.new_zeros(()))  # ()


class OpdAdvantageLoss(nn.Module):
    """Computes dense token-level OPD/GKD distillation losses on student rollouts."""

    def __init__(
        self,
        mode: OpdMode = "reverse_kl_advantage",
        jsd_beta: float = 0.5,
        clip_eps: float = 0.2,
        use_clipping: bool = False,
        temperature: float = 1.0,
    ) -> None:
        """Initialize distillation objective mode and hyperparameters."""
        super().__init__()
        if mode not in ("reverse_kl_advantage", "gkd_jsd", "forward_kl"):
            raise ValueError(f"Unsupported OPD mode: {mode!r}.")
        if not (0.0 < jsd_beta < 1.0):
            raise ValueError(f"jsd_beta must be in (0, 1), got {jsd_beta}.")
        if not (0.0 < clip_eps < 1.0):
            raise ValueError(f"clip_eps must be in (0, 1), got {clip_eps}.")
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}.")
        self.mode = mode
        self.jsd_beta = float(jsd_beta)
        self.clip_eps = float(clip_eps)
        self.use_clipping = bool(use_clipping)
        self.temperature = float(temperature)

    def _reverse_kl_advantage(
        self,
        student_log_probs: Tensor | None,
        teacher_log_probs: Tensor | None,
        old_log_probs: Tensor | None,
        token_mask: Tensor | None,
    ) -> dict[str, Tensor]:
        """Compute dense per-token reverse-KL advantage policy gradient loss."""
        if student_log_probs is None or teacher_log_probs is None:
            raise ValueError(
                "reverse_kl_advantage requires student_log_probs and teacher_log_probs."
            )
        if student_log_probs.shape != teacher_log_probs.shape:
            raise ValueError(
                f"Shape mismatch: student_log_probs={tuple(student_log_probs.shape)}, "
                f"teacher_log_probs={tuple(teacher_log_probs.shape)}."
            )
        # Step 1: compute detached dense token advantage log pi_T - log pi_S.
        advantage = teacher_log_probs.detach() - student_log_probs.detach()  # (B, T)
        # Step 2: compute unclipped or PPO-clipped surrogate per token.
        if self.use_clipping:
            if old_log_probs is None:
                raise ValueError("use_clipping=True requires old_log_probs.")
            if old_log_probs.shape != student_log_probs.shape:
                raise ValueError(
                    f"Shape mismatch: old_log_probs={tuple(old_log_probs.shape)}, "
                    f"student_log_probs={tuple(student_log_probs.shape)}."
                )
            log_ratio = student_log_probs - old_log_probs.detach()  # (B, T)
            ratio = torch.exp(log_ratio.clamp(-10.0, 10.0))  # (B, T)
            clipped = ratio.clamp(1.0 - self.clip_eps, 1.0 + self.clip_eps)  # (B, T)
            per_token = -torch.minimum(ratio * advantage, clipped * advantage)  # (B, T)
        else:
            per_token = -advantage * student_log_probs  # (B, T)
        # Step 3: mask-average loss and expose reverse KL diagnostic.
        loss = _masked_mean(per_token, token_mask)  # ()
        mean_adv = _masked_mean(advantage, token_mask)  # ()
        return {"loss": loss, "mean_advantage": mean_adv, "reverse_kl": -mean_adv}

    def _gkd_jsd(
        self,
        student_logits: Tensor | None,
        teacher_logits: Tensor | None,
        token_mask: Tensor | None,
    ) -> dict[str, Tensor]:
        """Compute GKD generalized Jensen-Shannon divergence over vocabulary logits."""
        if student_logits is None or teacher_logits is None:
            raise ValueError("gkd_jsd requires student_logits and teacher_logits.")
        if student_logits.shape != teacher_logits.shape:
            raise ValueError(
                f"Shape mismatch: student_logits={tuple(student_logits.shape)}, "
                f"teacher_logits={tuple(teacher_logits.shape)}."
            )
        # Step 1: temperature-scale logits and compute log-probabilities.
        t_scaled = teacher_logits.detach() / self.temperature  # (B, T, V)
        s_scaled = student_logits / self.temperature  # (B, T, V)
        log_p_t = F.log_softmax(t_scaled, dim=-1)  # (B, T, V)
        log_p_s = F.log_softmax(s_scaled, dim=-1)  # (B, T, V)
        p_t = log_p_t.exp()  # (B, T, V)
        p_s = log_p_s.exp()  # (B, T, V)
        # Step 2: compute log-space mixture to avoid underflow/overflow.
        log_beta = math.log(self.jsd_beta)
        log_one_minus_beta = math.log(1.0 - self.jsd_beta)
        log_p_mix = torch.logaddexp(log_p_t + log_beta, log_p_s + log_one_minus_beta)  # (B, T, V)
        # Step 3: combine safe KL terms into JSD_beta(p_T || p_S).
        kl_t_mix = _safe_kl_from_log_probs(p_t, log_p_t, log_p_mix)  # (B, T)
        kl_s_mix = _safe_kl_from_log_probs(p_s, log_p_s, log_p_mix)  # (B, T)
        per_token = self.jsd_beta * kl_t_mix + (1.0 - self.jsd_beta) * kl_s_mix  # (B, T)
        jsd = _masked_mean(per_token, token_mask)  # ()
        return {"loss": jsd, "jsd": jsd}

    def _forward_kl(
        self,
        student_logits: Tensor | None,
        teacher_logits: Tensor | None,
        token_mask: Tensor | None,
    ) -> dict[str, Tensor]:
        """Compute forward KL divergence KL(p_T || p_S) over vocabulary logits."""
        if student_logits is None or teacher_logits is None:
            raise ValueError("forward_kl requires student_logits and teacher_logits.")
        if student_logits.shape != teacher_logits.shape:
            raise ValueError(
                f"Shape mismatch: student_logits={tuple(student_logits.shape)}, "
                f"teacher_logits={tuple(teacher_logits.shape)}."
            )
        # Step 1: temperature-scale logits and compute log-probabilities.
        t_scaled = teacher_logits.detach() / self.temperature  # (B, T, V)
        s_scaled = student_logits / self.temperature  # (B, T, V)
        log_p_t = F.log_softmax(t_scaled, dim=-1)  # (B, T, V)
        log_p_s = F.log_softmax(s_scaled, dim=-1)  # (B, T, V)
        p_t = log_p_t.exp()  # (B, T, V)
        # Step 2: compute safe KL(p_T || p_S) and mask-average across tokens.
        per_token = _safe_kl_from_log_probs(p_t, log_p_t, log_p_s)  # (B, T)
        kl = _masked_mean(per_token, token_mask)  # ()
        return {"loss": kl, "forward_kl": kl}

    def forward(
        self,
        student_log_probs: Tensor | None = None,
        teacher_log_probs: Tensor | None = None,
        old_log_probs: Tensor | None = None,
        student_logits: Tensor | None = None,
        teacher_logits: Tensor | None = None,
        token_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Compute the configured OPD/GKD loss and scalar diagnostic tensors."""
        if self.mode == "reverse_kl_advantage":
            return self._reverse_kl_advantage(
                student_log_probs, teacher_log_probs, old_log_probs, token_mask
            )
        if self.mode == "gkd_jsd":
            return self._gkd_jsd(student_logits, teacher_logits, token_mask)
        return self._forward_kl(student_logits, teacher_logits, token_mask)
