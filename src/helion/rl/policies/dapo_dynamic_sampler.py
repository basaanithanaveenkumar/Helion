"""Dynamic sampling filter removing zero-variance rollout groups (DAPO)."""

import torch
from torch import Tensor


class DapoDynamicSampler:
    """Filters prompt groups whose rollout rewards have zero variance."""

    def __init__(self, eps: float = 1e-6) -> None:
        """Initialize the minimum reward spread required to keep a group."""
        if isinstance(eps, bool) or eps < 0.0:
            raise ValueError(f"eps must be >= 0.0, got {eps!r}.")
        self.eps = float(eps)

    def filter_groups(self, rewards: Tensor) -> dict[str, object]:
        """Filter ``(N, G)`` rewards to groups with ``max(r) - min(r) > eps``.

        Returns dict with ``kept_indices`` (1D LongTensor),
        ``dropped_all_pass`` (int), ``dropped_all_fail`` (int), and
        ``zero_var_frac`` (float).
        """
        if rewards.ndim != 2:
            raise ValueError(f"Expected 2D rewards (N, G), got shape {tuple(rewards.shape)}.")
        num_groups = int(rewards.shape[0])
        if num_groups == 0:
            return {
                "kept_indices": torch.empty(0, dtype=torch.long, device=rewards.device),
                "dropped_all_pass": 0,
                "dropped_all_fail": 0,
                "zero_var_frac": 0.0,
            }

        row_max = rewards.max(dim=-1).values  # (N,)
        row_min = rewards.min(dim=-1).values  # (N,)
        spread = row_max - row_min  # (N,)
        keep_mask = spread > self.eps  # (N,)
        kept_indices = torch.nonzero(keep_mask, as_tuple=False).squeeze(-1).long()  # (K,)

        dropped_mask = ~keep_mask  # (N,)
        dropped_all_pass = int((dropped_mask & (row_min > 0.0)).sum().item())
        dropped_all_fail = int((dropped_mask & (row_max <= 0.0)).sum().item())
        zero_var_frac = float(dropped_mask.to(torch.float32).mean().item())
        return {
            "kept_indices": kept_indices,
            "dropped_all_pass": dropped_all_pass,
            "dropped_all_fail": dropped_all_fail,
            "zero_var_frac": zero_var_frac,
        }
