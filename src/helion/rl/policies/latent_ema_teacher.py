"""Lazy exponential-moving-average teacher for LoopRPT baseline log-evidence."""

import copy
from collections.abc import Callable

import torch
import torch.nn as nn
from torch import Tensor


class LatentEmaTeacher:
    """Self-contained no-grad EMA copy ``phi <- tau * phi + (1 - tau) * theta``."""

    def __init__(self, tau: float = 0.999) -> None:
        """Validate EMA decay ``tau`` in ``[0, 1]``."""
        if isinstance(tau, bool) or not 0.0 <= float(tau) <= 1.0:
            raise ValueError(f"tau must be in [0.0, 1.0], got {tau!r}.")
        self.tau = float(tau)
        self._ema_model: nn.Module | None = None

    @property
    def is_initialized(self) -> bool:
        """Return whether the lazy EMA model copy has been created."""
        return self._ema_model is not None

    @property
    def model(self) -> nn.Module:
        """Return the internal EMA module or raise ``RuntimeError`` if uninitialized."""
        if self._ema_model is None:
            raise RuntimeError("LatentEmaTeacher is not initialized; call sync_from(model) first.")
        return self._ema_model

    def sync_from(self, model: nn.Module) -> None:
        """Lazily deepcopy ``model`` on first call, or apply in-place EMA update thereafter."""
        if self._ema_model is None:
            ema_copy = copy.deepcopy(model)
            ema_copy.eval()
            for param in ema_copy.parameters():
                param.requires_grad_(False)
            self._ema_model = ema_copy
            return
        with torch.no_grad():
            for ema_param, live_param in zip(
                self._ema_model.parameters(),
                model.parameters(),
                strict=True,
            ):
                ema_param.mul_(self.tau).add_(live_param.detach(), alpha=1.0 - self.tau)
            for ema_buf, live_buf in zip(
                self._ema_model.buffers(),
                model.buffers(),
                strict=True,
            ):
                ema_buf.copy_(live_buf.detach())

    def compute_log_evidence(self, forward_fn: Callable[[nn.Module], Tensor]) -> Tensor:
        """Evaluate ``forward_fn(self.model)`` under ``torch.no_grad()``."""
        teacher = self.model
        with torch.no_grad():
            return forward_fn(teacher)
