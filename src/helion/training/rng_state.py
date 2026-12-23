"""Pure-Python weights_only-safe RNG seeding, capture, and restoration."""

import random
from typing import Any

import numpy as np
import torch


class RngState:
    """Seeds, captures, and restores Python, NumPy, and PyTorch RNG states safely."""

    @staticmethod
    def seed_all(seed: int) -> None:
        """Seed Python ``random``, NumPy, and PyTorch (CPU + CUDA) deterministically."""
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    @staticmethod
    def capture() -> dict[str, Any]:
        """Return a ``weights_only=True``-compatible RNG state dictionary."""
        np_state = np.random.get_state()
        return {
            "python": random.getstate(),
            "numpy": [
                str(np_state[0]),
                np_state[1].tolist(),
                int(np_state[2]),
                int(np_state[3]),
                float(np_state[4]),
            ],
            "torch": torch.get_rng_state(),
        }

    @staticmethod
    def restore(state: dict[str, Any] | None) -> None:
        """Restore Python, NumPy, and PyTorch RNG states from ``capture()`` output."""
        if not isinstance(state, dict):
            return
        if "python" in state:
            random.setstate(state["python"])
        if "numpy" in state and isinstance(state["numpy"], (list, tuple)):
            ns = state["numpy"]
            np.random.set_state((ns[0], np.array(ns[1], dtype=np.uint32), ns[2], ns[3], ns[4]))
        if "torch" in state:
            torch.set_rng_state(state["torch"].cpu())
