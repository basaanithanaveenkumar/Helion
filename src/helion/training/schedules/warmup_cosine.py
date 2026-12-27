"""Fraction-based linear warmup + cosine decay learning rate schedule."""

import math

from torch.optim import Optimizer

from helion.core.registry import SCHEDULES


@SCHEDULES.register("warmup_cosine")
class WarmupCosine:
    """Learning rate schedule parameterized by fraction of training completed."""

    def __init__(
        self,
        base_lr: float,
        total_steps: int | None,
        warmup_fraction: float = 0.1,
        min_lr_ratio: float = 0.1,
        warmup_steps: int | None = None,
    ) -> None:
        """Validate schedule parameters (``total_steps=None`` holds ``base_lr`` after warmup)."""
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
        self.base_lr = base_lr
        self.total_steps = total_steps
        self.warmup_fraction = warmup_fraction
        self.min_lr_ratio = min_lr_ratio
        self.warmup_steps = warmup_steps
        self.cooldown_start: int | None = None
        self.cooldown_steps: int | None = None
        self.last_step = 0

    def start_cooldown(self, step: int, cooldown_steps: int) -> None:
        """Start WSD cosine decay from ``base_lr`` to ``min_lr`` at 0-based ``step``."""
        if step < 0:
            raise ValueError(f"step must be >= 0, got {step}.")
        if cooldown_steps < 1:
            raise ValueError(f"cooldown_steps must be >= 1, got {cooldown_steps}.")
        self.cooldown_start = step
        self.cooldown_steps = cooldown_steps

    def get_lr(self, step: int) -> float:
        """Return learning rate for 0-based ``step``."""
        if step < 0:
            raise ValueError(f"step must be >= 0, got {step}.")
        min_lr = self.base_lr * self.min_lr_ratio
        if self.total_steps is None:
            if self.warmup_steps is not None and self.warmup_steps > 0 and step < self.warmup_steps:
                return self.base_lr * float(step + 1) / float(self.warmup_steps)
            if self.cooldown_start is not None and self.cooldown_steps is not None:
                if step >= self.cooldown_start:
                    progress = min(1.0, float(step - self.cooldown_start) / float(self.cooldown_steps))  # noqa: E501
                    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
                    return min_lr + (self.base_lr - min_lr) * cosine
            return self.base_lr
        warmup_steps = (
            self.warmup_steps
            if self.warmup_steps is not None
            else int(round(self.total_steps * self.warmup_fraction))
        )
        if warmup_steps > 0 and step < warmup_steps:
            return self.base_lr * float(step + 1) / float(warmup_steps)
        if step >= self.total_steps:
            return min_lr
        decay_steps = max(1, self.total_steps - warmup_steps)
        progress = float(step - warmup_steps) / float(decay_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr + (self.base_lr - min_lr) * cosine

    def step(self, optimizer: Optimizer, step: int) -> float:
        """Apply scheduled LR, preserving per-group ``initial_lr`` ratios on multi-group opts."""
        lr = self.get_lr(step)
        scale = lr / self.base_lr
        groups = optimizer.param_groups
        if len(groups) == 1 and "initial_lr" not in groups[0]:
            groups[0]["lr"] = lr
        else:
            for group in groups:
                initial_lr = float(group.setdefault("initial_lr", float(group["lr"])))
                group["lr"] = initial_lr * scale
        self.last_step = step
        return lr

    def state_dict(self) -> dict[str, float | int | None]:
        """Return serializable schedule state."""
        return {
            "base_lr": self.base_lr,
            "total_steps": self.total_steps,
            "warmup_fraction": self.warmup_fraction,
            "min_lr_ratio": self.min_lr_ratio,
            "warmup_steps": self.warmup_steps,
            "cooldown_start": self.cooldown_start,
            "cooldown_steps": self.cooldown_steps,
            "last_step": self.last_step,
        }

    def load_state_dict(self, state: dict[str, float | int | None]) -> None:
        """Restore schedule state."""
        self.base_lr = float(state["base_lr"])
        total = state["total_steps"]
        self.total_steps = int(total) if total is not None else None
        self.warmup_fraction = float(state["warmup_fraction"])
        self.min_lr_ratio = float(state["min_lr_ratio"])
        ws = state.get("warmup_steps")
        self.warmup_steps = int(ws) if ws is not None else None
        cs = state.get("cooldown_start")
        self.cooldown_start = int(cs) if cs is not None else None
        cd = state.get("cooldown_steps")
        self.cooldown_steps = int(cd) if cd is not None else None
        self.last_step = int(state.get("last_step", 0))
