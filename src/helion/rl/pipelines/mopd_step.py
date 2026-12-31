"""Single-step Multi-Domain On-Policy Distillation (MOPD) optimization pipeline."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.optim import Optimizer

from helion.rl.algorithms.opd_advantage_loss import OpdAdvantageLoss
from helion.rl.config.opd_config import OpdConfig
from helion.rl.policies.specialist_teacher_router import SpecialistTeacherRouter


def _extract_logits(output: Tensor | dict[str, Tensor]) -> Tensor:
    """Return the logits tensor from a module output tensor or dict."""
    return output["logits"] if isinstance(output, dict) else output


def _gather_log_probs(logits: Tensor, target_ids: Tensor, temperature: float) -> Tensor:
    """Compute temperature-scaled token log-probs gathered at ``target_ids``."""
    scaled = logits / temperature  # (B, T, V)
    log_probs = F.log_softmax(scaled, dim=-1)  # (B, T, V)
    index = target_ids.unsqueeze(-1)  # (B, T, 1)
    return log_probs.gather(dim=-1, index=index).squeeze(-1)  # (B, T)


class MopdStep:
    """Executes one weighted multi-domain on-policy distillation update step."""

    def __init__(
        self,
        config: OpdConfig,
        student: nn.Module,
        router: SpecialistTeacherRouter,
        optimizer: Optimizer,
    ) -> None:
        """Bind MOPD config, student policy, specialist router, and optimizer."""
        self.config = config
        self.student = student
        self.router = router
        self.optimizer = optimizer
        self.loss_fn = OpdAdvantageLoss(
            mode=config.mode,
            jsd_beta=config.jsd_beta,
            clip_eps=config.clip_eps,
            use_clipping=config.use_clipping,
            temperature=config.temperature,
        )

    def _compute_domain_loss(self, domain: str, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        """Run student and frozen teacher forward passes for one domain batch."""
        input_ids = batch["input_ids"]  # (B, T)
        target_ids = batch["target_ids"]  # (B, T)
        token_mask = batch.get("token_mask")  # (B, T) | None
        old_log_probs = batch.get("old_log_probs")  # (B, T) | None
        student_logits = _extract_logits(self.student(input_ids))  # (B, T, V)
        teacher_logits = self.router.route_logits(domain, input_ids)  # (B, T, V)
        student_lp: Tensor | None = None
        teacher_lp: Tensor | None = None
        if self.config.mode == "reverse_kl_advantage":
            temp = self.config.temperature
            student_lp = _gather_log_probs(student_logits, target_ids, temp)  # (B, T)
            teacher_lp = _gather_log_probs(teacher_logits, target_ids, temp)  # (B, T)
        return self.loss_fn(
            student_log_probs=student_lp,
            teacher_log_probs=teacher_lp,
            old_log_probs=old_log_probs,
            student_logits=student_logits,
            teacher_logits=teacher_logits,
            token_mask=token_mask,
        )

    def run_step(self, domain_batches: dict[str, dict[str, Tensor]]) -> dict[str, float]:
        """Run one weighted MOPD optimization step across ``domain_batches``."""
        if not domain_batches:
            raise ValueError("domain_batches must be non-empty.")
        self.optimizer.zero_grad(set_to_none=True)
        total_loss: Tensor | None = None
        adv_vals: list[float] = []
        rkl_vals: list[float] = []
        jsd_vals: list[float] = []
        fkl_vals: list[float] = []
        telemetry: dict[str, float] = {}
        for domain, batch in domain_batches.items():
            out = self._compute_domain_loss(domain, batch)
            weight = self.config.domain_weights.get(domain, 1.0)
            weighted = weight * out["loss"]  # ()
            total_loss = weighted if total_loss is None else total_loss + weighted  # ()
            telemetry[f"opd_domain_loss_{domain}"] = float(out["loss"].detach().item())
            if "mean_advantage" in out:
                adv_vals.append(float(out["mean_advantage"].detach().item()))
            if "reverse_kl" in out:
                rkl_vals.append(float(out["reverse_kl"].detach().item()))
            if "jsd" in out:
                jsd_vals.append(float(out["jsd"].detach().item()))
            if "forward_kl" in out:
                fkl_vals.append(float(out["forward_kl"].detach().item()))
        if total_loss is None:
            raise RuntimeError("total_loss was not accumulated.")
        total_loss.backward()
        if self.config.grad_clip_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(self.student.parameters(), self.config.grad_clip_norm)
        self.optimizer.step()
        telemetry["opd_loss"] = float(total_loss.detach().item())
        telemetry["opd_mean_advantage"] = sum(adv_vals) / len(adv_vals) if adv_vals else 0.0
        telemetry["opd_reverse_kl"] = sum(rkl_vals) / len(rkl_vals) if rkl_vals else 0.0
        telemetry["opd_jsd"] = sum(jsd_vals) / len(jsd_vals) if jsd_vals else 0.0
        telemetry["opd_forward_kl"] = sum(fkl_vals) / len(fkl_vals) if fkl_vals else 0.0
        return telemetry
