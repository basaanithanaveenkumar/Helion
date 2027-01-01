"""Single optimization step executing gradient-accumulated DPO updates."""

from typing import Any

import torch
import torch.nn as nn
from torch import Tensor
from torch.optim import Optimizer

from helion.losses.objectives.dpo_loss import DpoLoss
from helion.rl.config.dpo_config import DpoConfig

_METRIC_NAMES = (
    "loss",
    "dpo_loss",
    "sft_nll",
    "chosen_reward",
    "rejected_reward",
    "reward_margin",
    "reward_accuracy",
)


class DpoStep:
    """Runs one optimizer step of DPO using live ``ref_model``, precomputed logps, or ref-free."""

    def __init__(
        self,
        config: DpoConfig,
        model: nn.Module,
        optimizer: Optimizer,
        ref_model: nn.Module | None = None,
        device: torch.device | None = None,
    ) -> None:
        """Bind DPO config, policy model, optimizer, optional frozen reference model, and device."""
        self.config = config
        self.model = model
        self.optimizer = optimizer
        self.ref_model = ref_model
        self.device = device
        if self.ref_model is not None:
            self.ref_model.eval()
            for param in self.ref_model.parameters():
                param.requires_grad_(False)
        self.loss_fn = DpoLoss(
            beta=config.beta,
            loss_type=config.loss_type,
            label_smoothing=config.label_smoothing,
            sft_loss_weight=config.sft_loss_weight,
            reference_free=config.reference_free,
        )

    @staticmethod
    def _extract_logits(output: Any) -> Tensor:
        """Extract logits tensor ``(B, T, V)`` from a raw Tensor or model output dict."""
        if isinstance(output, Tensor):
            return output
        if isinstance(output, dict) and "logits" in output:
            return output["logits"]
        raise TypeError(
            f"Model forward must return a logits Tensor or dict with 'logits', got {type(output)}."
        )

    def _move_batch(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        if self.device is None:
            return batch
        return {k: v.to(self.device) if isinstance(v, Tensor) else v for k, v in batch.items()}

    def _compute_pair_logps(
        self, model: nn.Module, batch: dict[str, Tensor], average_log_prob: bool
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Compute ``(chosen_logps, rejected_logps, chosen_avg_nll)`` for one microbatch."""
        chosen_logits = self._extract_logits(model(batch["chosen_input_ids"]))  # (B, T_c, V)
        rejected_logits = self._extract_logits(model(batch["rejected_input_ids"]))  # (B, T_r, V)
        chosen_logps, chosen_counts = DpoLoss.sequence_log_probs(
            chosen_logits, batch["chosen_labels"], average_log_prob=average_log_prob
        )  # (B,), (B,)
        rejected_logps, _ = DpoLoss.sequence_log_probs(
            rejected_logits, batch["rejected_labels"], average_log_prob=average_log_prob
        )  # (B,)
        chosen_avg_nll = -chosen_logps if average_log_prob else -(chosen_logps / chosen_counts)  # (B,)  # noqa: E501
        return chosen_logps, rejected_logps, chosen_avg_nll

    def _resolve_ref_logps(
        self, batch: dict[str, Tensor], average_log_prob: bool
    ) -> tuple[Tensor | None, Tensor | None]:
        """Resolve reference log-probs from batch cache or frozen ``ref_model`` forward."""
        if self.config.reference_free:
            return None, None
        if "ref_chosen_logps" in batch and "ref_rejected_logps" in batch:
            return batch["ref_chosen_logps"].detach(), batch["ref_rejected_logps"].detach()
        if self.ref_model is None:
            raise ValueError(
                "DpoStep requires ref_model or precomputed ref_chosen_logps/ref_rejected_logps "
                "when reference_free=False."
            )
        with torch.no_grad():
            ref_c, ref_r, _ = self._compute_pair_logps(self.ref_model, batch, average_log_prob)
        return ref_c, ref_r

    def run_step(self, batches: list[dict[str, Tensor]]) -> dict[str, float]:
        """Run one gradient-accumulated DPO optimization step and return averaged metrics."""
        if not batches:
            raise ValueError("DpoStep.run_step requires at least one microbatch.")
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        average_log_prob = self.config.loss_type == "length_normalized"
        scale = 1.0 / float(len(batches))
        totals = {name: 0.0 for name in _METRIC_NAMES}
        for raw_batch in batches:
            batch = self._move_batch(raw_batch)
            pol_c, pol_r, chosen_avg_nll = self._compute_pair_logps(
                self.model, batch, average_log_prob
            )
            ref_c, ref_r = self._resolve_ref_logps(batch, average_log_prob)
            out = self.loss_fn(
                policy_chosen_logps=pol_c,
                policy_rejected_logps=pol_r,
                ref_chosen_logps=ref_c,
                ref_rejected_logps=ref_r,
                chosen_avg_nll=chosen_avg_nll,
            )
            (out["loss"] * scale).backward()
            for name in _METRIC_NAMES:
                totals[name] += float(out[name].detach().item()) * scale
        if self.config.grad_clip_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip_norm)
        self.optimizer.step()
        return totals
