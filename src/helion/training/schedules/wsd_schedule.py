"""Warmup-Stable-Decay (WSD) learning rate schedule with pluggable decay curves."""

import math
from typing import Literal

from torch.optim import Optimizer

from helion.core.registry import SCHEDULES

DecayType = Literal["minus_sqrt", "linear", "cosine"]
_VALID_DECAYS = frozenset({"minus_sqrt", "linear", "cosine"})


@SCHEDULES.register("wsd")
class WsdSchedule:
    """Linear warmup, constant plateau, and ``minus_sqrt``, ``linear``, or ``cosine`` decay."""

    def __init__(
        self,
        base_lr: float,
        total_steps: int | None = None,
        warmup_fraction: float = 0.01,
        min_lr_ratio: float = 0.01,
        warmup_steps: int | None = None,
        decay_type: DecayType = "minus_sqrt",
        decay_fraction: float = 0.15,
    ) -> None:
        """Validate WSD schedule parameters (``total_steps=None`` stays flat until cooldown)."""
        if base_lr <= 0.0:
            raise ValueError(f"base_lr must be > 0, got {base_lr}.")
        if total_steps is not None and total_steps < 1:
            raise ValueError(f"total_steps must be >= 1, got {total_steps}.")
        if not 0.0 <= warmup_fraction < 1.0:
            raise ValueError(f"warmup_fraction must be in [0, 1), got {warmup_fraction}.")
        if not 0.0 <= min_lr_ratio <= 1.0:
            raise ValueError(f"min_lr_ratio must be in [0, 1], got {min_lr_ratio}.")
        if warmup_steps is not None and warmup_steps < 0:
            raise ValueError(f"warmup_steps must be >= 0, got {warmup_steps}.")
        if decay_type not in _VALID_DECAYS:
            raise ValueError(f"decay_type must be one of {sorted(_VALID_DECAYS)}, got {decay_type!r}.")  # noqa: E501
        if not 0.0 <= decay_fraction <= 1.0:
            raise ValueError(f"decay_fraction must be in [0, 1], got {decay_fraction}.")
        self.base_lr = base_lr
        self.total_steps = total_steps
        self.warmup_fraction = warmup_fraction
        self.min_lr_ratio = min_lr_ratio
        self.warmup_steps = warmup_steps
        self.decay_type: DecayType = decay_type
        self.decay_fraction = decay_fraction
        self.cooldown_start: int | None = None
        self.cooldown_steps: int | None = None
        self.last_step = 0

    def start_cooldown(self, step: int, cooldown_steps: int) -> None:
        """Begin decay from ``base_lr`` to ``min_lr`` at 0-based ``step``."""
        if step < 0:
            raise ValueError(f"step must be >= 0, got {step}.")
        if cooldown_steps < 1:
            raise ValueError(f"cooldown_steps must be >= 1, got {cooldown_steps}.")
        self.cooldown_start = step
        self.cooldown_steps = cooldown_steps

    def _decay_factor(self, progress: float) -> float:
        """Return multiplier in ``[0, 1]`` for normalized decay progress in ``[0, 1]``."""
        p = min(max(progress, 0.0), 1.0)
        if self.decay_type == "minus_sqrt":
            return 1.0 - math.sqrt(p)
        if self.decay_type == "linear":
            return 1.0 - p
        return 0.5 * (1.0 + math.cos(math.pi * p))

    def _apply_decay(self, progress: float) -> float:
        min_lr = self.base_lr * self.min_lr_ratio
        return min_lr + (self.base_lr - min_lr) * self._decay_factor(progress)

    def get_lr(self, step: int) -> float:
        """Return learning rate for 0-based ``step``."""
        if step < 0:
            raise ValueError(f"step must be >= 0, got {step}.")
        if self.warmup_steps is not None:
            warmup_end = self.warmup_steps
        elif self.total_steps is not None:
            warmup_end = int(round(self.total_steps * self.warmup_fraction))
        else:
            warmup_end = 0
        if warmup_end > 0 and step < warmup_end:
            return self.base_lr * float(step + 1) / float(warmup_end)
        if self.cooldown_start is not None and self.cooldown_steps is not None:
            if step >= self.cooldown_start:
                progress = float(step - self.cooldown_start) / float(self.cooldown_steps)
                return self._apply_decay(progress)
            return self.base_lr
        if self.total_steps is not None and self.decay_fraction > 0.0:
            decay_len = max(1, int(round(self.total_steps * self.decay_fraction)))
            decay_start = max(warmup_end, self.total_steps - decay_len)
            if step >= decay_start:
                progress = float(step - decay_start) / float(max(1, self.total_steps - decay_start))
                return self._apply_decay(progress)
        return self.base_lr

    def step(self, optimizer: Optimizer, step: int) -> float:
        """Update optimizer parameter-group learning rates preserving ``lr_scale``."""
        lr = self.get_lr(step)
        for group in optimizer.param_groups:
            group["lr"] = lr * float(group.get("lr_scale", 1.0))
        self.last_step = step + 1
        return lr

    def state_dict(self) -> dict[str, int | float | str | None]:
        """Return JSON-serializable schedule state for checkpoint resume."""
        return {
            "base_lr": self.base_lr,
            "total_steps": self.total_steps,
            "warmup_fraction": self.warmup_fraction,
            "min_lr_ratio": self.min_lr_ratio,
            "warmup_steps": self.warmup_steps,
            "decay_type": self.decay_type,
            "decay_fraction": self.decay_fraction,
            "cooldown_start": self.cooldown_start,
            "cooldown_steps": self.cooldown_steps,
            "last_step": self.last_step,
        }

    def load_state_dict(self, state: dict[str, int | float | str | None]) -> None:
        """Restore cooldown and step state from a saved checkpoint."""
        cs = state.get("cooldown_start")
        cd = state.get("cooldown_steps")
        self.cooldown_start = int(cs) if cs is not None else None
        self.cooldown_steps = int(cd) if cd is not None else None
        self.last_step = int(state.get("last_step") or 0)
