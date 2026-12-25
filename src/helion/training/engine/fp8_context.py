"""Optional Transformer Engine FP8 autocast context manager."""

from contextlib import AbstractContextManager, nullcontext
from typing import Any

import torch

VALID_FP8_RECIPES = ("delayed_scaling", "block_scaling", "current_scaling")


class Fp8Context:
    """Context manager enabling Transformer Engine FP8 autocast on SM89+ GPUs."""

    def __init__(self, enabled: bool = False, recipe: str = "delayed_scaling") -> None:
        """Validate the requested FP8 recipe and store enablement flag."""
        if recipe not in VALID_FP8_RECIPES:
            raise ValueError(
                f"Invalid fp8_recipe {recipe!r}. Expected one of {VALID_FP8_RECIPES}."
            )
        self.enabled = enabled
        self.recipe = recipe
        self._ctx: AbstractContextManager[Any] | None = None

    @staticmethod
    def is_available() -> bool:
        """Return True if transformer-engine is importable on an SM89+ CUDA GPU."""
        if not torch.cuda.is_available():
            return False
        if torch.cuda.get_device_capability() < (8, 9):
            return False
        try:
            import transformer_engine.pytorch  # noqa: F401
        except ImportError:
            return False
        return True

    def _build_recipe(self, te_recipe: Any) -> Any:
        """Construct the Transformer Engine recipe matching ``self.recipe``."""
        recipe_map = {
            "delayed_scaling": "DelayedScaling",
            "block_scaling": "Float8BlockScaling",
            "current_scaling": "Float8CurrentScaling",
        }
        attr = recipe_map[self.recipe]
        recipe_cls = getattr(te_recipe, attr, None)
        if recipe_cls is None:
            raise RuntimeError(
                f"Installed transformer-engine does not provide recipe {attr!r} "
                f"for fp8_recipe={self.recipe!r}."
            )
        return recipe_cls()

    def __enter__(self) -> "Fp8Context":
        """Enter FP8 autocast when enabled, or a no-op context when disabled."""
        if not self.enabled:
            self._ctx = nullcontext()
            self._ctx.__enter__()
            return self
        if not torch.cuda.is_available():
            raise RuntimeError(
                "FP8 training (use_fp8=True) requires a CUDA GPU with compute capability "
                ">= (8, 9) (Hopper/Ada/Blackwell) and the transformer-engine package."
            )
        cap = torch.cuda.get_device_capability()
        if cap < (8, 9):
            raise RuntimeError(
                f"FP8 training (use_fp8=True) requires Hopper/Ada/Blackwell (SM89+), "
                f"but detected CUDA compute capability {cap[0]}.{cap[1]} (SM{cap[0]}{cap[1]}). "
                "Install transformer-engine on an SM89+ GPU or set use_fp8: false."
            )
        try:
            import transformer_engine.common.recipe as te_recipe
            import transformer_engine.pytorch as te
        except ImportError as exc:
            raise RuntimeError(
                "FP8 training (use_fp8=True) requires the transformer-engine package "
                "on Hopper/Blackwell (SM89+) GPUs, but it is not installed."
            ) from exc
        fp8_recipe = self._build_recipe(te_recipe)
        self._ctx = te.fp8_autocast(enabled=True, fp8_recipe=fp8_recipe)
        self._ctx.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool | None:
        """Exit the active autocast context."""
        if self._ctx is None:
            return None
        ctx, self._ctx = self._ctx, None
        return ctx.__exit__(exc_type, exc_val, exc_tb)
