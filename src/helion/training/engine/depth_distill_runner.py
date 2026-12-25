"""Single-step executor for depth distillation from high-loop teacher to low-loop student."""

from contextlib import nullcontext
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor
from torch.optim import Optimizer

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
        """Bind config, model, optimizer, device, distillation loss, and optional CE loss."""
        self.config = config
        self.model = model
        self.optimizer = optimizer
        self.device = device
        use_fp16 = config.precision == "fp16" and device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
        self.distill_loss = DepthDistillLoss(temperature=config.temperature)
        self.ce_loss = CrossEntropyLoss()

    def _autocast(self) -> Any:
        if self.device.type == "cuda" and self.config.precision in ("bf16", "fp16"):
            dtype = torch.bfloat16 if self.config.precision == "bf16" else torch.float16
            return torch.autocast(device_type="cuda", dtype=dtype)
        if self.device.type == "cpu" and self.config.precision == "bf16":
            return torch.autocast(device_type="cpu", dtype=torch.bfloat16)
        return nullcontext()

    def _forward_losses(
        self,
        input_ids: Tensor,
        labels: Tensor | None,
        mask: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Compute teacher logits (eval, no_grad), student logits (train), and combined losses."""
        self.model.eval()
        with torch.no_grad():
            teacher_out = self.model(input_ids, num_loops=self.config.teacher_loops)
            teacher_logits = teacher_out["logits"]  # (B, T, V)
        self.model.train()
        student_out = self.model(input_ids, num_loops=self.config.student_loops)
        student_logits = student_out["logits"]  # (B, T, V)
        distill_loss = self.distill_loss(
            student_logits, teacher_logits, labels=labels, loss_mask=mask
        )["loss"]  # ()
        ce_loss = distill_loss.new_zeros(())  # ()
        if self.config.ce_weight > 0.0:
            if labels is None:
                raise ValueError("labels are required in batch when ce_weight > 0.0.")
            ce_loss = self.ce_loss(student_logits, labels, loss_mask=mask)["loss"]  # ()
        total_loss = (
            self.config.distill_weight * distill_loss + self.config.ce_weight * ce_loss
        )  # ()
        return total_loss, distill_loss, ce_loss

    def run_step(self, batch: dict[str, Tensor]) -> dict[str, float]:
        """Execute one depth distillation optimization step and return scalar metrics."""
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        input_ids = batch["input_ids"].to(self.device)  # (B, T)
        labels = batch["labels"].to(self.device) if "labels" in batch else None  # (B, T)
        mask = batch["loss_mask"].to(self.device) if "loss_mask" in batch else None  # (B, T)
        with self._autocast():
            total_loss, distill_loss, ce_loss = self._forward_losses(input_ids, labels, mask)
        self.scaler.scale(total_loss).backward()
        if self.scaler.is_enabled():
            self.scaler.unscale_(self.optimizer)
        clip = self.config.grad_clip_norm if self.config.grad_clip_norm > 0 else float("inf")
        grad_norm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), clip).item())
        self.scaler.step(self.optimizer)
        self.scaler.update()
        lr = float(self.optimizer.param_groups[0]["lr"])
        return {
            "loss": float(total_loss.detach().item()),
            "distill_loss": float(distill_loss.detach().item()),
            "ce_loss": float(ce_loss.detach().item()),
            "learning_rate": lr,
            "grad_norm": grad_norm,
            "student_loops": float(self.config.student_loops),
            "teacher_loops": float(self.config.teacher_loops),
        }
