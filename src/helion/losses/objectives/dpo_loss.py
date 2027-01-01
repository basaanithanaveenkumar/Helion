"""Direct Preference Optimization (DPO) objective with IPO and SFT NLL anchor options."""

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from helion.core.registry import LOSSES

_VALID_LOSS_TYPES = ("sigmoid", "length_normalized", "ipo")


@LOSSES.register("dpo_loss")
class DpoLoss(nn.Module):
    """Computes DPO (sigmoid / length-normalized / IPO) loss with optional SFT NLL anchor."""

    def __init__(
        self,
        beta: float = 0.1,
        loss_type: Literal["sigmoid", "length_normalized", "ipo"] = "sigmoid",
        label_smoothing: float = 0.0,
        sft_loss_weight: float = 0.0,
        reference_free: bool = False,
    ) -> None:
        """Validate DPO hyperparameters and configure loss variant."""
        super().__init__()
        if beta <= 0.0:
            raise ValueError(f"beta must be > 0, got {beta}.")
        if loss_type not in _VALID_LOSS_TYPES:
            raise ValueError(
                f"loss_type must be one of {_VALID_LOSS_TYPES}, got {loss_type!r}."
            )
        if not 0.0 <= label_smoothing < 0.5:
            raise ValueError(f"label_smoothing must be in [0.0, 0.5), got {label_smoothing}.")
        if sft_loss_weight < 0.0:
            raise ValueError(f"sft_loss_weight must be >= 0, got {sft_loss_weight}.")
        self.beta = float(beta)
        self.loss_type = loss_type
        self.label_smoothing = float(label_smoothing)
        self.sft_loss_weight = float(sft_loss_weight)
        self.reference_free = bool(reference_free)

    @staticmethod
    def sequence_log_probs(
        logits: Tensor,
        labels: Tensor,
        ignore_index: int = -100,
        average_log_prob: bool = False,
    ) -> tuple[Tensor, Tensor]:
        """Return causal next-token response log-probs ``(B,)`` and valid counts ``(B,)``."""
        if logits.ndim != 3 or labels.ndim != 2:
            raise ValueError(
                f"Expected logits (B, T, V) and labels (B, T), "
                f"got {tuple(logits.shape)} and {tuple(labels.shape)}."
            )
        if logits.shape[:2] != labels.shape:
            raise ValueError(
                f"Shape mismatch: logits[:2]={tuple(logits.shape[:2])}, "
                f"labels={tuple(labels.shape)}."
            )
        shift_logits = logits[:, :-1, :].float()  # (B, T-1, V)
        shift_labels = labels[:, 1:]  # (B, T-1)
        mask = shift_labels != ignore_index  # (B, T-1)
        safe_labels = shift_labels.clamp_min(0)  # (B, T-1)
        log_probs = F.log_softmax(shift_logits, dim=-1)  # (B, T-1, V)
        gathered = torch.gather(log_probs, dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)  # (B, T-1)  # noqa: E501
        masked = gathered * mask.to(gathered.dtype)  # (B, T-1)
        summed = masked.sum(dim=-1)  # (B,)
        counts = mask.sum(dim=-1).to(summed.dtype).clamp_min(1.0)  # (B,)
        seq_logp = summed / counts if average_log_prob else summed  # (B,)
        return seq_logp, counts

    def _validate_inputs(
        self,
        policy_chosen_logps: Tensor,
        policy_rejected_logps: Tensor,
        ref_chosen_logps: Tensor | None,
        ref_rejected_logps: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        """Validate 1D ``(B,)`` log-prob shapes and resolve reference tensors."""
        if policy_chosen_logps.ndim != 1 or policy_chosen_logps.shape != policy_rejected_logps.shape:  # noqa: E501
            raise ValueError(
                f"Expected matching 1D policy log-prob tensors, got "
                f"{tuple(policy_chosen_logps.shape)} and {tuple(policy_rejected_logps.shape)}."
            )
        if self.reference_free:
            zeros = torch.zeros_like(policy_chosen_logps)  # (B,)
            return zeros, zeros
        if ref_chosen_logps is None or ref_rejected_logps is None:
            raise ValueError(
                "ref_chosen_logps and ref_rejected_logps are required when reference_free=False."
            )
        if (
            ref_chosen_logps.shape != policy_chosen_logps.shape
            or ref_rejected_logps.shape != policy_chosen_logps.shape
        ):
            raise ValueError("Reference log-prob shapes must match policy log-prob shape.")
        return ref_chosen_logps, ref_rejected_logps

    def forward(
        self,
        policy_chosen_logps: Tensor,
        policy_rejected_logps: Tensor,
        ref_chosen_logps: Tensor | None = None,
        ref_rejected_logps: Tensor | None = None,
        chosen_avg_nll: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Compute DPO objective, optional SFT NLL anchor, and detached reward diagnostics."""
        # Step 1: validate input shapes and resolve reference log-probs.
        ref_chosen, ref_rejected = self._validate_inputs(
            policy_chosen_logps, policy_rejected_logps, ref_chosen_logps, ref_rejected_logps
        )  # (B,), (B,)
        # Step 2: compute log-ratio margin relative to the reference policy.
        pi_logratios = policy_chosen_logps - policy_rejected_logps  # (B,)
        ref_logratios = ref_chosen - ref_rejected  # (B,)
        logits = pi_logratios - ref_logratios  # (B,)
        # Step 3: apply configured preference loss (sigmoid / length_normalized / ipo).
        if self.loss_type == "ipo":
            target_margin = 1.0 / (2.0 * self.beta)  # scalar float
            per_pair = (logits - target_margin).pow(2)  # (B,)
        else:
            eps = self.label_smoothing  # scalar float
            pos_term = -F.logsigmoid(self.beta * logits)  # (B,)
            neg_term = -F.logsigmoid(-self.beta * logits)  # (B,)
            per_pair = (1.0 - eps) * pos_term + eps * neg_term  # (B,)
        dpo_loss = per_pair.mean()  # ()
        # Step 4: add optional SFT NLL anchor on chosen responses.
        if self.sft_loss_weight > 0.0 and chosen_avg_nll is not None:
            sft_nll = chosen_avg_nll.mean()  # ()
            total_loss = dpo_loss + self.sft_loss_weight * sft_nll  # ()
        else:
            sft_nll = torch.zeros_like(dpo_loss)  # ()
            total_loss = dpo_loss  # ()
        # Step 5: compute detached implicit reward diagnostics for logging.
        chosen_rewards = (self.beta * (policy_chosen_logps - ref_chosen)).detach()  # (B,)
        rejected_rewards = (self.beta * (policy_rejected_logps - ref_rejected)).detach()  # (B,)
        reward_margin = (chosen_rewards - rejected_rewards).mean()  # ()
        reward_accuracy = (chosen_rewards > rejected_rewards).float().mean()  # ()
        return {
            "loss": total_loss,
            "dpo_loss": dpo_loss,
            "sft_nll": sft_nll,
            "chosen_reward": chosen_rewards.mean(),
            "rejected_reward": rejected_rewards.mean(),
            "reward_margin": reward_margin,
            "reward_accuracy": reward_accuracy,
        }
