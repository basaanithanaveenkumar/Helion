"""Warmup scheduler that trains only unmatched parameters after partial checkpoint load."""

from typing import Any, Literal

import torch.nn as nn
from loguru import logger


class NewParamWarmupScheduler:
    """Freezes matched parameters for ``warmup_steps`` so new layers adapt first."""

    def __init__(
        self,
        model: nn.Module,
        unmatched_param_names: list[str],
        warmup_steps: int,
    ) -> None:
        """Bind ``model``, the list of unmatched parameter names, and warmup duration."""
        if warmup_steps < 0:
            raise ValueError(f"warmup_steps must be >= 0, got {warmup_steps}.")
        self.model = model
        self.unmatched_names: set[str] = set(unmatched_param_names)
        self.warmup_steps = int(warmup_steps)
        self.active = self.warmup_steps > 0 and bool(self.unmatched_names)
        self._applied_phase: Literal["none", "frozen", "full"] = "none"

    def apply(self, step: int) -> None:
        """Apply freeze (``step <= warmup_steps``) or full unfreeze to ``model`` parameters."""
        if not self.active or step > self.warmup_steps:
            if self._applied_phase != "full":
                for param in self.model.parameters():
                    param.requires_grad = True
                if self._applied_phase == "frozen":
                    logger.info(
                        "New-param warmup complete at step {}; unfroze all model parameters.",
                        step,
                    )
                self._applied_phase = "full"
            return

        if self._applied_phase != "frozen":
            n_train, n_frozen = 0, 0
            for name, param in self.model.named_parameters():
                is_new = name in self.unmatched_names
                param.requires_grad = is_new
                if is_new:
                    n_train += param.numel()
                else:
                    n_frozen += param.numel()
            logger.info(
                "New-param warmup active for steps 1..{}: training {} unmatched params, "
                "freezing {} matched params.",
                self.warmup_steps,
                n_train,
                n_frozen,
            )
            self._applied_phase = "frozen"

    def state_dict(self) -> dict[str, Any]:
        """Serialize scheduler state for exact ``--resume`` continuation."""
        return {
            "unmatched_names": sorted(self.unmatched_names),
            "warmup_steps": self.warmup_steps,
            "active": self.active,
            "applied_phase": self._applied_phase,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore scheduler state from a checkpoint dictionary."""
        self.unmatched_names = set(state.get("unmatched_names", ()))
        self.warmup_steps = int(state.get("warmup_steps", 0))
        self.active = bool(state.get("active", False))
        # Reset to "none" so the next apply(step) re-applies requires_grad on the live model.
        self._applied_phase = "none"
