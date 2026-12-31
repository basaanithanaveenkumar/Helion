"""DAPO-style dynamic sampling filter removing zero-variance RPT rollout groups."""

from typing import Any

from torch import Tensor


def _normalize_group_list(group_rewards: list[Tensor] | Tensor) -> list[Tensor]:
    """Convert a 2D ``(N, G)`` tensor or list of 1D ``(G,)`` tensors into a list."""
    if isinstance(group_rewards, Tensor):
        if group_rewards.ndim != 2:
            raise ValueError(
                f"Expected 2D group_rewards (N, G), got {tuple(group_rewards.shape)}."
            )
        return [group_rewards[i] for i in range(group_rewards.shape[0])]
    return list(group_rewards)


def _select_variable_groups(groups: list[Tensor], variance_eps: float) -> tuple[list[int], int]:
    """Return indices of groups with reward spread > ``variance_eps`` and drop count."""
    kept_indices: list[int] = []
    zero_var_count = 0
    for idx, rewards in enumerate(groups):
        if rewards.ndim != 1 or rewards.numel() == 0:
            raise ValueError(
                f"Each group reward tensor must be non-empty 1D, got {tuple(rewards.shape)}."
            )
        spread = float((rewards.max() - rewards.min()).detach().item())
        if spread > variance_eps:
            kept_indices.append(idx)
        else:
            zero_var_count += 1
    return kept_indices, zero_var_count


class DynamicSamplingFilter:
    """Drops rollout groups with zero reward variance after a configurable warmup step."""

    def __init__(
        self,
        enabled: bool = True,
        start_step: int = 500,
        variance_eps: float = 1e-8,
    ) -> None:
        """Initialize dynamic sampling gate, warmup step, and variance epsilon."""
        if start_step < 0:
            raise ValueError(f"start_step must be >= 0, got {start_step}.")
        if variance_eps < 0.0:
            raise ValueError(f"variance_eps must be >= 0, got {variance_eps}.")
        self.enabled = bool(enabled)
        self.start_step = int(start_step)
        self.variance_eps = float(variance_eps)

    def filter_groups(
        self,
        group_rewards: list[Tensor] | Tensor,
        step: int,
    ) -> dict[str, Any]:
        """Filter zero-variance groups when ``enabled`` and ``step >= start_step``.

        Returns ``{"kept_indices": list[int], "zero_var_group_frac": float, "is_active": bool}``.
        """
        groups = _normalize_group_list(group_rewards)
        total = len(groups)
        if not (self.enabled and step >= self.start_step):
            return {
                "kept_indices": list(range(total)),
                "zero_var_group_frac": 0.0,
                "is_active": False,
            }
        if total == 0:
            return {"kept_indices": [], "zero_var_group_frac": 0.0, "is_active": True}
        kept_indices, zero_var_count = _select_variable_groups(groups, self.variance_eps)
        return {
            "kept_indices": kept_indices,
            "zero_var_group_frac": zero_var_count / float(total),
            "is_active": True,
        }
