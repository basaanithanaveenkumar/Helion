"""Lagged EMA / frozen / live no-think teacher for RLP information-gain baselines."""

import copy
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

TeacherMode = Literal["ema", "frozen", "live"]


def _extract_logits(output: object) -> Tensor:
    """Extract logits tensor from a model returning either a dict or a raw tensor."""
    if isinstance(output, dict):
        logits = output.get("logits")
        if not isinstance(logits, Tensor):
            raise TypeError("Model dict output must contain a Tensor under key 'logits'.")
        return logits
    if isinstance(output, Tensor):
        return output
    raise TypeError(f"Unsupported model output type: {type(output).__name__}.")


class EmaTeacher:
    """Provides no-think target log-evidence baselines using EMA, frozen, or live weights."""

    def __init__(
        self,
        mode: TeacherMode = "ema",
        tau: float = 0.999,
    ) -> None:
        """Initialize teacher mode (``ema``, ``frozen``, or ``live``) and decay ``tau``."""
        if mode not in ("ema", "frozen", "live"):
            raise ValueError(f"mode must be 'ema', 'frozen', or 'live', got {mode!r}.")
        if isinstance(tau, bool) or not (0.0 <= float(tau) <= 1.0):
            raise ValueError(f"tau must be in [0, 1], got {tau!r}.")
        self.mode: TeacherMode = mode
        self.tau: float = float(tau)
        self._teacher_model: nn.Module | None = None

    @property
    def teacher_model(self) -> nn.Module | None:
        """Return the lazily instantiated teacher copy, or ``None`` if uninitialized/live."""
        return self._teacher_model

    def ensure_initialized(self, student: nn.Module) -> nn.Module:
        """Lazily deep-copy ``student`` into eval, no-grad mode (or return ``student`` if live)."""
        if self.mode == "live":
            return student
        if self._teacher_model is None:
            copied = copy.deepcopy(student)
            copied.eval()
            for param in copied.parameters():
                param.requires_grad_(False)
            self._teacher_model = copied
        return self._teacher_model

    @torch.no_grad()
    def update(self, student: nn.Module) -> None:
        """Apply ``phi = tau * phi + (1 - tau) * theta`` to floating tensors when ``mode='ema'``."""
        if self.mode != "ema":
            return
        teacher = self.ensure_initialized(student)
        one_minus_tau = 1.0 - self.tau
        for phi, theta in zip(teacher.parameters(), student.parameters(), strict=True):
            if phi.is_floating_point():
                phi.mul_(self.tau).add_(theta.detach(), alpha=one_minus_tau)
        for phi_buf, theta_buf in zip(teacher.buffers(), student.buffers(), strict=True):
            if phi_buf.is_floating_point():
                phi_buf.mul_(self.tau).add_(theta_buf.detach(), alpha=one_minus_tau)

    def _validate_evidence_inputs(
        self, input_ids: Tensor, positions: Tensor, lookahead_k: int
    ) -> None:
        """Validate shapes and bounds for ``log_evidence``."""
        if lookahead_k < 1:
            raise ValueError(f"lookahead_k must be >= 1, got {lookahead_k}.")
        if input_ids.ndim != 2 or positions.ndim != 2:
            raise ValueError(
                f"Expected 2D input_ids and positions, got {tuple(input_ids.shape)} "
                f"and {tuple(positions.shape)}."
            )
        batch_size, seq_len = input_ids.shape
        if positions.shape[0] != batch_size:
            raise ValueError(
                f"Batch mismatch: input_ids B={batch_size}, positions B={positions.shape[0]}."
            )
        if (positions < 1).any() or (positions > seq_len - lookahead_k).any():
            raise ValueError(f"All positions must satisfy 1 <= t <= {seq_len - lookahead_k}.")

    @torch.no_grad()
    def log_evidence(
        self,
        student: nn.Module,
        input_ids: Tensor,
        positions: Tensor,
        lookahead_k: int = 1,
    ) -> Tensor:
        """Return no-grad FP32 summed log-evidence ``(B, M)`` over ``k`` lookahead target tokens."""
        self._validate_evidence_inputs(input_ids, positions, lookahead_k)
        batch_size = input_ids.shape[0]
        model = self.ensure_initialized(student)
        was_training = model.training
        model.eval()
        try:
            logits = _extract_logits(model(input_ids))  # (B, T, V)
        finally:
            if was_training:
                model.train()
        log_probs = F.log_softmax(logits.float(), dim=-1)  # (B, T, V)
        evidence = torch.zeros(
            (batch_size, positions.shape[1]), dtype=torch.float32, device=logits.device
        )  # (B, M)
        batch_idx = torch.arange(batch_size, device=logits.device).unsqueeze(1)  # (B, 1)
        for offset in range(lookahead_k):
            target_pos = positions + offset  # (B, M)
            target_ids = input_ids[batch_idx, target_pos]  # (B, M)
            evidence = evidence + log_probs[batch_idx, target_pos - 1, target_ids]  # (B, M)
        return evidence
