"""Proxy top-k entropy filter for selecting hard RPT training positions."""

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class ProxyEntropyFilter(nn.Module):
    """Computes safe FP32 top-k Shannon entropy and difficulty splits over logits."""

    def __init__(
        self,
        top_k: int = 16,
        min_entropy_threshold: float = 0.5,
        entropy_thresholds: tuple[float, float, float] = (0.5, 1.0, 1.5),
    ) -> None:
        """Initialize top-k cutoff, selection floor, and easy/medium/hard thresholds."""
        super().__init__()
        if top_k < 2:
            raise ValueError(f"top_k must be >= 2, got {top_k}.")
        low, mid, high = entropy_thresholds
        if low < 0.0 or not (low < mid < high):
            raise ValueError(
                f"entropy_thresholds must be non-negative and strictly increasing, "
                f"got {entropy_thresholds}."
            )
        if min_entropy_threshold < 0.0:
            raise ValueError(
                f"min_entropy_threshold must be >= 0, got {min_entropy_threshold}."
            )
        self.top_k = int(top_k)
        self.min_entropy_threshold = float(min_entropy_threshold)
        self.entropy_thresholds = (float(low), float(mid), float(high))

    def forward(self, logits: Tensor) -> dict[str, Any]:
        """Return ``entropies``, ``selected_mask``, and ``difficulty_splits`` for ``(B, T, V)``."""
        if logits.ndim != 3:
            raise ValueError(f"Expected 3D logits (B, T, V), got {tuple(logits.shape)}.")
        # Step 1: cast to float32 and keep the top-k candidate logits per position.
        k = min(self.top_k, logits.shape[-1])
        logits_fp32 = logits.float()  # (B, T, V)
        topk_vals, _ = torch.topk(logits_fp32, k=k, dim=-1)  # (B, T, k)
        # Step 2: compute normalized log-probs and safe Shannon entropy (avoid 0 * -inf NaN).
        log_probs = F.log_softmax(topk_vals, dim=-1)  # (B, T, k)
        probs = log_probs.exp()  # (B, T, k)
        safe_lp = torch.where(probs > 0, log_probs, log_probs.new_zeros(()))  # (B, T, k)
        entropies = -(probs * safe_lp).sum(dim=-1)  # (B, T)
        # Step 3: build selection mask and cumulative difficulty splits.
        selected_mask = entropies >= self.min_entropy_threshold  # (B, T)
        low, mid, high = self.entropy_thresholds
        difficulty_splits = {
            "easy": entropies >= low,  # (B, T)
            "medium": entropies >= mid,  # (B, T)
            "hard": entropies >= high,  # (B, T)
        }
        return {
            "entropies": entropies,
            "selected_mask": selected_mask,
            "difficulty_splits": difficulty_splits,
        }
