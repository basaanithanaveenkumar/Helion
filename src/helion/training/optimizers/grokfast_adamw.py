"""AdamW optimizer with Grokfast exponential moving average gradient filtering."""

from collections.abc import Callable, Iterable
from typing import Any

import torch
from torch import Tensor
from torch.optim import AdamW


class GrokfastAdamW(AdamW):
    """``torch.optim.AdamW`` with Grokfast EMA slow-gradient amplification.

    Stores each parameter's ``grokfast_ema`` buffer inside ``self.state[p]`` so
    ``state_dict()`` and ``load_state_dict()`` preserve filter state on resume.
    """

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 3e-4,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.1,
        amsgrad: bool = False,
        grokfast_alpha: float = 0.98,
        grokfast_lamb: float = 2.0,
    ) -> None:
        """Validate Grokfast hyperparameters and initialize ``AdamW``."""
        if not 0.0 <= grokfast_alpha < 1.0:
            raise ValueError(f"grokfast_alpha must be in [0.0, 1.0), got {grokfast_alpha}.")
        if grokfast_lamb < 0.0:
            raise ValueError(f"grokfast_lamb must be >= 0.0, got {grokfast_lamb}.")
        self.grokfast_alpha = grokfast_alpha
        self.grokfast_lamb = grokfast_lamb
        super().__init__(
            params,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            amsgrad=amsgrad,
        )

    def _apply_grokfast_ema(self) -> list[tuple[Tensor, Tensor]]:
        """Update Grokfast EMA buffers and amplify slow gradient components in-place.

        New EMA buffers are returned and attached after ``super().step()`` so
        ``AdamW._init_group`` still sees an empty state dict on the first step.
        """
        alpha = self.grokfast_alpha
        lamb = self.grokfast_lamb
        pending: list[tuple[Tensor, Tensor]] = []
        for group in self.param_groups:
            for param in group["params"]:
                if param.grad is None:
                    continue
                grad = param.grad.detach()
                state = self.state[param]
                if "grokfast_ema" not in state:
                    ema = grad.clone()
                    pending.append((param, ema))
                else:
                    ema = state["grokfast_ema"]
                    ema.mul_(alpha).add_(grad, alpha=1.0 - alpha)
                param.grad.add_(ema, alpha=lamb)
        return pending

    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        """Apply Grokfast EMA gradient filtering, then perform an ``AdamW`` step."""
        with torch.no_grad():
            pending = self._apply_grokfast_ema()
        loss = super().step(closure)
        for param, ema in pending:
            self.state[param]["grokfast_ema"] = ema
        return loss
