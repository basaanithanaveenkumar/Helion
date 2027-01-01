"""Single-step executor for depth distillation from high-loop teacher to low-loop student."""

from contextlib import nullcontext
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor
from torch.optim import Optimizer

from helion.evaluation.loop_health_probe import LoopHealthProbe
from helion.losses.objectives.cross_entropy import CrossEntropyLoss
from helion.losses.objectives.depth_distill_loss import DepthDistillLoss
from helion.training.engine.depth_distill_config import DepthDistillConfig


class DepthDistillRunner:
    """Runs one optimization step distilling a high-loop teacher into a low-loop student."""

    def __init__(
        self,
        config: DepthDistillConfig,
        model: nn.Module,
        optimizer: Optimizer,
        device: torch.device,
    ) -> None:
        """Bind config, model, optimizer, device, distillation loss, CE loss, and loop probe."""
        self.config = config
        self.model = model
        self.optimizer = optimizer
        self.device = device
        use_fp16 = config.precision == "fp16" and device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
        self.distill_loss = DepthDistillLoss(temperature=config.temperature)
        self.ce_loss = CrossEntropyLoss()
        self.loop_probe = LoopHealthProbe()

    def _autocast(self) -> Any:
        if self.device.type == "cuda" and self.config.precision in ("bf16", "fp16"):
            dtype = torch.bfloat16 if self.config.precision == "bf16" else torch.float16
            return torch.autocast(device_type="cuda", dtype=dtype)
        if self.device.type == "cpu" and self.config.precision == "bf16":
            return torch.autocast(device_type="cpu", dtype=torch.bfloat16)
        return nullcontext()

    def _valid_count(self, batch: dict[str, Tensor]) -> float:
        """Count valid target tokens in a micro-batch for exact token-weighted averaging."""
        if "labels" in batch:
            valid = (batch["labels"] != -100).float()  # (B, T)
            mask = batch.get("loss_mask")
            if mask is not None:
                valid = valid * mask.to(valid)  # (B, T)
            return float(valid.sum().item())
        if "loss_mask" in batch:
            mask_fp32 = batch["loss_mask"].float()  # (B, T)
            return float(mask_fp32.sum().item())
        return float(batch["input_ids"].numel())

    def _generate_on_policy(self, prompt_ids: Tensor) -> Tensor:
        """Greedily roll out ``max_new_tokens`` from the student at ``student_loops``."""
        seq = prompt_ids
        max_len = getattr(self.model, "max_seq_len", None)
        if max_len is None and hasattr(self.model, "rope") and self.model.rope is not None:
            max_len = getattr(self.model.rope, "max_seq_len", None)
        self.model.eval()
        with self._autocast(), torch.no_grad():
            for _ in range(self.config.max_new_tokens):
                if max_len is not None and seq.shape[1] >= int(max_len):
                    break
                out = self.model(seq, num_loops=self.config.student_loops)
                last_logits = out["logits"][:, -1, :]  # (B, V)
                next_tok = last_logits.argmax(dim=-1, keepdim=True)  # (B, 1)
                seq = torch.cat([seq, next_tok], dim=1)  # (B, T + k)
        return seq

    def _align_rollout_targets(
        self, input_ids: Tensor, labels: Tensor | None, mask: Tensor | None
    ) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
        """Keep CE masked on generated tokens while enabling KL on all generated tokens."""
        extra = input_ids.shape[1]
        if labels is not None:
            base_len = labels.shape[1]
        elif mask is not None:
            base_len = mask.shape[1]
        else:
            base_len = extra
        distill_mask = mask
        if extra > base_len:
            pad_len = extra - base_len
            if labels is not None:
                valid_prompt = (labels != -100).float()  # (B, T_prompt)
                if mask is not None:
                    valid_prompt = valid_prompt * mask.to(valid_prompt)  # (B, T_prompt)
                distill_mask = torch.nn.functional.pad(
                    valid_prompt, (0, pad_len), value=1.0
                )  # (B, T_total)
                labels = torch.nn.functional.pad(labels, (0, pad_len), value=-100)  # (B, T_total)
            elif mask is not None:
                distill_mask = torch.nn.functional.pad(
                    mask, (0, pad_len), value=1.0
                )  # (B, T_total)
        return labels, mask, distill_mask

    def _forward_losses(
        self,
        input_ids: Tensor,
        labels: Tensor | None,
        mask: Tensor | None,
        distill_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, dict[str, Any]]:
        """Compute teacher logits (eval, no_grad), student logits (train), and combined losses."""
        # Step 1: run teacher forward pass in eval mode without gradients.
        self.model.eval()
        with torch.no_grad():
            teacher_out = self.model(input_ids, num_loops=self.config.teacher_loops)
            teacher_logits = teacher_out["logits"]  # (B, T, V)
        # Step 2: run student forward pass in train mode.
        self.model.train()
        student_out = self.model(input_ids, num_loops=self.config.student_loops)
        student_logits = student_out["logits"]  # (B, T, V)
        # Step 3: compute distillation loss, optional CE loss, and optional MoE aux loss.
        is_on_policy_masked = self.config.on_policy_generate and distill_mask is not None
        d_labels = None if is_on_policy_masked else labels
        d_mask = distill_mask if distill_mask is not None else mask
        distill_out = self.distill_loss(
            student_logits, teacher_logits, labels=d_labels, loss_mask=d_mask
        )
        distill_loss = distill_out["loss"]  # ()
        ce_loss = distill_loss.new_zeros(())  # ()
        if self.config.ce_weight > 0.0:
            if labels is None:
                raise ValueError("labels are required in batch when ce_weight > 0.0.")
            ce_out = self.ce_loss(student_logits, labels, loss_mask=mask)
            ce_loss = ce_out["loss"]  # ()
        raw_moe_aux = student_out.get("aux_losses", {}).get("moe_balance")
        if raw_moe_aux is not None and self.config.moe_aux_coeff > 0.0:
            moe_aux = raw_moe_aux * self.config.moe_aux_coeff  # ()
        else:
            moe_aux = distill_loss.new_zeros(())  # ()
        # Step 4: combine weighted loss terms.
        weighted_distill = self.config.distill_weight * distill_loss  # ()
        weighted_ce = self.config.ce_weight * ce_loss  # ()
        total_loss = weighted_distill + weighted_ce + moe_aux  # ()
        diag = student_out.get("diagnostics") or {}
        return total_loss, distill_loss, ce_loss, moe_aux, diag

    def _micro_step(
        self, batch: dict[str, Tensor], weight: float
    ) -> tuple[float, float, float, float, dict[str, Any]]:
        """Run one weighted micro-batch backward pass and return detached scalars + diagnostics."""
        input_ids = batch["input_ids"].to(self.device)  # (B, T)
        labels = batch["labels"].to(self.device) if "labels" in batch else None  # (B, T)
        mask = batch["loss_mask"].to(self.device) if "loss_mask" in batch else None  # (B, T)
        distill_mask = None
        if self.config.on_policy_generate:
            input_ids = self._generate_on_policy(input_ids)  # (B, T + K)
            labels, mask, distill_mask = self._align_rollout_targets(input_ids, labels, mask)
        with self._autocast():
            total, distill, ce, moe_aux, diag = self._forward_losses(
                input_ids, labels, mask, distill_mask
            )
        self.scaler.scale(total * weight).backward()
        return (
            float(total.detach().item()) * weight,
            float(distill.detach().item()) * weight,
            float(ce.detach().item()) * weight,
            float(moe_aux.detach().item()) * weight,
            diag,
        )

    def _aggregate_expert_loads(self, diags: list[dict[str, Any]]) -> list[Tensor]:
        """Average per-layer MoE expert load tensors across micro-batches."""
        seqs: list[list[Tensor]] = [d["expert_load"] for d in diags if d.get("expert_load")]
        if not seqs:
            return []
        num_layers = len(seqs[0])
        averaged: list[Tensor] = []
        for layer_idx in range(num_layers):
            layer_loads = [s[layer_idx].detach().float() for s in seqs]
            stacked = torch.stack(layer_loads)  # (num_micro_batches, E)
            mean_load = stacked.mean(dim=0)  # (E,)
            averaged.append(mean_load)
        return averaged

    def _finish_optimizer_step(self, diags: list[dict[str, Any]]) -> float:
        """Unscale, clip gradients, step optimizer, and update MoE router biases."""
        if self.scaler.is_enabled():
            self.scaler.unscale_(self.optimizer)
        clip = self.config.grad_clip_norm if self.config.grad_clip_norm > 0 else float("inf")
        grad_norm_tensor = torch.nn.utils.clip_grad_norm_(self.model.parameters(), clip)
        grad_norm = float(grad_norm_tensor.item())
        self.scaler.step(self.optimizer)
        self.scaler.update()
        avg_loads = self._aggregate_expert_loads(diags)
        update_fn = getattr(self.model, "update_router_biases", None)
        if avg_loads and self.config.router_bias_rate > 0.0 and callable(update_fn):
            update_fn(avg_loads, self.config.router_bias_rate)
        return grad_norm

    def run_step(
        self, batch_or_batches: dict[str, Tensor] | list[dict[str, Tensor]]
    ) -> dict[str, float]:
        """Execute one depth distillation step over one batch or a list of micro-batches."""
        batches = [batch_or_batches] if isinstance(batch_or_batches, dict) else batch_or_batches
        if not batches:
            raise ValueError("batch_or_batches must contain at least one micro-batch.")
        counts = [self._valid_count(b) for b in batches]
        total_valid = sum(counts)
        weights = [c / total_valid if total_valid > 0 else 1.0 / len(batches) for c in counts]
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        loss_sum = distill_sum = ce_sum = moe_sum = 0.0
        diags: list[dict[str, Any]] = []
        for batch, weight in zip(batches, weights, strict=True):
            t_val, d_val, c_val, m_val, diag = self._micro_step(batch, weight)
            loss_sum += t_val
            distill_sum += d_val
            ce_sum += c_val
            moe_sum += m_val
            diags.append(diag)
        grad_norm = self._finish_optimizer_step(diags)
        metrics: dict[str, float] = {
            "loss": loss_sum,
            "distill_loss": distill_sum,
            "ce_loss": ce_sum,
            "moe_aux_loss": moe_sum,
            "learning_rate": float(self.optimizer.param_groups[0]["lr"]),
            "grad_norm": grad_norm,
            "student_loops": float(self.config.student_loops),
            "teacher_loops": float(self.config.teacher_loops),
        }
        last_diag = diags[-1]
        if last_diag.get("loop_act_rms"):
            metrics.update(self.loop_probe.inspect(self.model, last_diag))
        return metrics
