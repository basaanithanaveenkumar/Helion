"""Online per-sample strict all-k depth self-distillation controller for pretraining."""

from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from helion.losses.objectives.chunked_kl_distill_loss import ChunkedKlDistillLoss
from helion.losses.objectives.cross_entropy import CrossEntropyLoss
from helion.losses.objectives.fused_linear_cross_entropy import FusedLinearCrossEntropy
from helion.training.engine.online_depth_distill_config import OnlineDepthDistillConfig


class OnlineDepthDistiller:
    """Evaluates candidate loop depths and distills ``teacher -> student`` on qualifying rows."""

    def __init__(
        self,
        config: OnlineDepthDistillConfig,
        fused_ce: FusedLinearCrossEntropy,
        ce_loss: CrossEntropyLoss,
    ) -> None:
        """Bind config, CE backends, and chunked KL distillation loss."""
        self.config = config
        self.fused_ce = fused_ce
        self.ce_loss = ce_loss
        self.kl_loss = ChunkedKlDistillLoss(
            kl_mode=config.kl_mode, temperature=config.temperature, chunk_size=config.chunk_size,
        )

    def should_distill(
        self, step: int, *, in_cooldown: bool, warmup_end_step: int
    ) -> bool:
        """Return True when online self-distillation is scheduled to run on ``step``."""
        if not self.config.enabled:
            return False
        effective_start = (
            self.config.start_step if self.config.start_step is not None else warmup_end_step
        )
        if step <= effective_start:
            return False
        mode = self.config.schedule_mode
        if mode == "every_step":
            return True
        if mode == "every_n_steps":
            return ((step - effective_start - 1) % self.config.every_n_steps) == 0
        return in_cooldown

    def evaluate_gate(
        self, ce_by_k: dict[int, Tensor], valid_mask: Tensor
    ) -> dict[str, Tensor]:
        """Apply strict all-``k`` per-sample CE and PPL percentage improvement gate."""
        teacher_k = self.config.teacher_loops
        if teacher_k not in ce_by_k:
            raise ValueError(f"teacher_loops={teacher_k} missing from ce_by_k keys.")
        other_keys = [k for k in ce_by_k if k != teacher_k]
        if not other_keys:
            raise ValueError("ce_by_k must contain at least one non-teacher loop depth.")
        teacher_ce = ce_by_k[teacher_k].float()  # (B,)
        other_ce = torch.stack([ce_by_k[k].float() for k in other_keys], dim=0)  # (K-1, B)
        best_other_ce = other_ce.min(dim=0).values  # (B,)
        teacher_ppl = torch.exp(teacher_ce.clamp(max=80.0))  # (B,)
        best_other_ppl = torch.exp(best_other_ce.clamp(max=80.0))  # (B,)
        loss_improv_pct = ((best_other_ce - teacher_ce) / best_other_ce.clamp_min(1e-8)) * 100.0  # (B,)  # noqa: E501
        ppl_improv_pct = ((best_other_ppl - teacher_ppl) / best_other_ppl.clamp_min(1e-8)) * 100.0  # (B,)  # noqa: E501
        has_tokens = valid_mask.sum(dim=-1) > 0  # (B,)
        qualifies = (
            has_tokens
            & torch.isfinite(teacher_ce)
            & torch.isfinite(best_other_ce)
            & (teacher_ce < best_other_ce)
            & (loss_improv_pct >= self.config.min_loss_improvement_pct)
            & (ppl_improv_pct >= self.config.min_ppl_improvement_pct)
        )  # (B,)
        accept_frac = qualifies.float().mean() if qualifies.numel() > 0 else teacher_ce.new_zeros(())  # noqa: E501
        return {
            "qualifies": qualifies, "loss_improv_pct": loss_improv_pct,
            "ppl_improv_pct": ppl_improv_pct, "accept_frac": accept_frac,
        }

    def _per_sample_ce(self, per_token_loss: Tensor, valid_mask: Tensor) -> Tensor:
        tok_sum = per_token_loss.detach().float().sum(dim=-1)  # (B,)
        denom = valid_mask.float().sum(dim=-1).clamp_min(1.0)  # (B,)
        return tok_sum / denom  # (B,)

    def _eval_candidate_loop(
        self, model: nn.Module, input_ids: Tensor, labels: Tensor,
        mask: Tensor | None, k: int, use_hidden: bool, keep_payload: bool,
    ) -> tuple[Tensor, Tensor | None]:
        was_training = model.training
        model.eval()
        try:
            with torch.no_grad():
                fwd_kw: dict[str, Any] = {"num_loops": k}
                if use_hidden:
                    fwd_kw["return_hidden"] = True
                out = model(input_ids, **fwd_kw)
                if use_hidden and out.get("hidden_states") is not None:
                    h_states = out["hidden_states"]  # (B, T, D)
                    ce_res = self.fused_ce(
                        h_states, model.lm_head.weight, labels,  # type: ignore[union-attr]
                        loss_mask=mask, z_loss_coeff=0.0,
                    )
                    payload = h_states.detach() if keep_payload else None
                else:
                    logits = out["logits"]  # (B, T, V)
                    ce_res = self.ce_loss(logits, labels, loss_mask=mask)
                    payload = logits.detach() if keep_payload else None
                valid = (labels != -100).float()  # (B, T)
                if mask is not None:
                    valid = valid * mask.to(valid)  # (B, T)
                return self._per_sample_ce(ce_res["per_token_loss"], valid), payload
        finally:
            if was_training:
                model.train()

    def _empty_result(self, device: torch.device, batch_size: int) -> dict[str, Any]:
        return {
            "kl_loss": torch.zeros((), device=device, dtype=torch.float32),
            "qualifies": torch.zeros((batch_size,), device=device, dtype=torch.bool),
            "accept_frac": 0.0, "loss_improv_pct": 0.0, "ppl_improv_pct": 0.0,
            "distilled_samples": 0, "evaluated_samples": batch_size,
        }

    def _collect_candidate_ces(
        self, model: nn.Module, input_ids: Tensor, labels: Tensor, valid_mask: Tensor,
        loss_mask: Tensor | None, student_per_token_loss: Tensor, use_hidden: bool, max_loops: int,
    ) -> tuple[dict[int, Tensor], Tensor | None]:
        ce_by_k: dict[int, Tensor] = {
            self.config.student_loops: self._per_sample_ce(student_per_token_loss, valid_mask)
        }
        teacher_payload: Tensor | None = None
        for cand_k in self.config.compare_loops:
            if cand_k == self.config.student_loops or cand_k > max_loops:
                continue
            ce_k, payload = self._eval_candidate_loop(
                model, input_ids, labels, loss_mask, cand_k, use_hidden,
                keep_payload=(cand_k == self.config.teacher_loops),
            )
            ce_by_k[cand_k] = ce_k
            if cand_k == self.config.teacher_loops:
                teacher_payload = payload
        return ce_by_k, teacher_payload

    def _run_kl(
        self, student_hidden: Tensor | None, student_logits: Tensor | None,
        teacher_payload: Tensor, lm_head_weight: Tensor | None,
        labels: Tensor, distill_mask: Tensor, use_hidden: bool,
    ) -> Tensor:
        if use_hidden:
            return self.kl_loss(
                student_hidden=student_hidden, teacher_hidden=teacher_payload,
                lm_head_weight=lm_head_weight, labels=labels, loss_mask=distill_mask,
            )["loss"]
        return self.kl_loss(
            student_logits=student_logits, teacher_logits=teacher_payload,
            labels=labels, loss_mask=distill_mask,
        )["loss"]

    def compute_distill_loss(
        self, model: nn.Module, input_ids: Tensor, labels: Tensor, valid_mask: Tensor,
        loss_mask: Tensor | None, student_per_token_loss: Tensor,
        student_hidden: Tensor | None = None, student_logits: Tensor | None = None,
        lm_head_weight: Tensor | None = None,
    ) -> dict[str, Any]:
        """Compare all candidate depths and compute masked KL for qualifying samples."""
        batch_size = input_ids.size(0)
        max_loops = int(getattr(model, "max_loops", self.config.teacher_loops))
        if self.config.teacher_loops > max_loops:
            return self._empty_result(input_ids.device, batch_size)
        use_hidden = student_hidden is not None and lm_head_weight is not None
        ce_by_k, teacher_payload = self._collect_candidate_ces(
            model, input_ids, labels, valid_mask, loss_mask, student_per_token_loss,
            use_hidden, max_loops,
        )
        gate = self.evaluate_gate(ce_by_k, valid_mask)
        qualifies = gate["qualifies"]  # (B,)
        distilled_count = int(qualifies.sum().item())
        mean_loss_improv = float(gate["loss_improv_pct"].mean().item())
        mean_ppl_improv = float(gate["ppl_improv_pct"].mean().item())
        if distilled_count == 0 or teacher_payload is None:
            out = self._empty_result(input_ids.device, batch_size)
            out["loss_improv_pct"], out["ppl_improv_pct"] = mean_loss_improv, mean_ppl_improv
            return out
        distill_mask = valid_mask * qualifies.to(valid_mask.dtype).unsqueeze(-1)  # (B, T)
        kl = self._run_kl(
            student_hidden, student_logits, teacher_payload, lm_head_weight,
            labels, distill_mask, use_hidden,
        )
        return {
            "kl_loss": kl, "qualifies": qualifies,
            "accept_frac": float(gate["accept_frac"].item()),
            "loss_improv_pct": mean_loss_improv, "ppl_improv_pct": mean_ppl_improv,
            "distilled_samples": distilled_count, "evaluated_samples": batch_size,
        }
