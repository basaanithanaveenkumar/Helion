"""Composite loss combinator weighting per-microbatch losses by recurrent loop depth k."""

import math
from collections.abc import Sequence

import torch
import torch.nn as nn
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LOSSES

_VALID_MODES = ("proportional", "linear_offset", "endpoint", "custom_map")


def _validate_custom_weights(custom_weights: dict[int, float] | None) -> dict[int, float] | None:
    """Validate optional custom loop-depth weight mapping."""
    if custom_weights is None:
        return None
    if not custom_weights:
        raise ValueError("custom_weights must not be empty when set.")
    validated: dict[int, float] = {}
    for raw_k, raw_w in custom_weights.items():
        if isinstance(raw_k, bool) or not isinstance(raw_k, int) or raw_k < 1:
            raise ValueError(f"custom_weights key must be an int >= 1, got {raw_k!r}.")
        weight = float(raw_w)
        if not math.isfinite(weight) or weight <= 0.0:
            raise ValueError(f"custom_weights[{raw_k}] must be a finite float > 0, got {raw_w!r}.")
        validated[raw_k] = weight
    return validated


@LOSSES.register("loop_depth_weighted_loss")
class LoopDepthWeightedLoss(nn.Module):
    """Weights scalar per-sample or per-microbatch losses according to loop depth ``k``."""

    input_ports = (
        PortSpec("losses", ("N",), "floating"),
        PortSpec("loop_depths", ("N",), "int64"),
    )
    output_ports = (
        PortSpec("loss", (), "floating"),
        PortSpec("weights", ("N",), "floating"),
        PortSpec("mean_weight", (), "floating"),
    )

    mode: str
    base_weight: float
    step_increment: float
    max_bonus: float
    custom_weights: dict[int, float] | None
    normalize_across_step: bool

    def __init__(
        self,
        mode: str = "proportional",
        base_weight: float = 1.0,
        step_increment: float = 0.10,
        max_bonus: float = 0.80,
        custom_weights: dict[int, float] | None = None,
        normalize_across_step: bool = False,
    ) -> None:
        """Validate weighting mode, numeric parameters, and optional custom lookup map."""
        super().__init__()
        if mode not in _VALID_MODES:
            raise ValueError(f"Unsupported mode {mode!r}; expected one of {_VALID_MODES}.")
        if not math.isfinite(base_weight) or base_weight <= 0.0:
            raise ValueError(f"base_weight must be a finite float > 0, got {base_weight!r}.")
        if not math.isfinite(step_increment) or step_increment < 0.0:
            raise ValueError(f"step_increment must be a finite float >= 0, got {step_increment!r}.")
        if not math.isfinite(max_bonus) or max_bonus < 0.0:
            raise ValueError(f"max_bonus must be a finite float >= 0, got {max_bonus!r}.")
        validated_map = _validate_custom_weights(custom_weights)
        if mode == "custom_map" and validated_map is None:
            raise ValueError("custom_weights must be provided when mode='custom_map'.")
        self.mode = mode
        self.base_weight = float(base_weight)
        self.step_increment = float(step_increment)
        self.max_bonus = float(max_bonus)
        self.custom_weights = validated_map
        self.normalize_across_step = bool(normalize_across_step)

    def weight_for_k(self, k: int, k_max: int | None = None) -> float:
        """Return the unnormalized positive scalar weight for loop depth ``k``."""
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError(f"Loop depth k must be an int >= 1 (not bool), got {k!r}.")
        if self.mode == "proportional":
            # k=1 stays at base_weight; deeper passes add step_increment * k (k=8 -> 1.8).
            return self.base_weight if k == 1 else self.base_weight + self.step_increment * k
        if self.mode == "linear_offset":
            return self.base_weight + self.step_increment * (k - 1)
        if self.mode == "endpoint":
            if k_max is None or isinstance(k_max, bool) or k_max < 1:
                raise ValueError(f"endpoint mode requires k_max >= 1, got {k_max!r}.")
            if k > k_max:
                raise ValueError(f"Loop depth k={k} exceeds k_max={k_max}.")
            if k_max == 1:
                return self.base_weight
            return self.base_weight + self.max_bonus * (k - 1) / (k_max - 1)
        assert self.custom_weights is not None
        if k not in self.custom_weights:
            raise KeyError(
                f"Loop depth k={k} not found in custom_weights: {sorted(self.custom_weights)}."
            )
        return self.custom_weights[k]

    def compute_weights(
        self,
        loop_depths: Sequence[int],
        k_max: int | None = None,
        sample_weights: Sequence[float] | None = None,
    ) -> list[float]:
        """Compute per-item loop-depth weights, optionally normalized to unit mean."""
        if not loop_depths:
            raise ValueError("loop_depths must not be empty.")
        effective_max = k_max
        if self.mode == "endpoint" and effective_max is None:
            for k in loop_depths:
                if isinstance(k, bool) or not isinstance(k, int) or k < 1:
                    raise ValueError(f"Loop depth k must be an int >= 1 (not bool), got {k!r}.")
            effective_max = max(loop_depths)
        raw = [self.weight_for_k(k, k_max=effective_max) for k in loop_depths]
        if not self.normalize_across_step:
            return raw
        if sample_weights is None:
            mean_w = sum(raw) / float(len(raw))
        else:
            if len(sample_weights) != len(loop_depths):
                raise ValueError(
                    f"sample_weights length {len(sample_weights)} != "
                    f"loop_depths length {len(loop_depths)}."
                )
            sw_floats = [float(s) for s in sample_weights]
            if any(not math.isfinite(s) or s < 0.0 for s in sw_floats):
                raise ValueError("sample_weights must be finite and non-negative.")
            sw_sum = sum(sw_floats)
            if sw_sum <= 0.0:
                raise ValueError("sample_weights must have a positive sum.")
            mean_w = sum(s * w for s, w in zip(sw_floats, raw, strict=True)) / sw_sum
        return [w / mean_w for w in raw]

    def forward(
        self,
        losses: Tensor,
        loop_depths: Tensor,
        k_max: int | None = None,
    ) -> dict[str, Tensor]:
        """Compute weighted scalar loss and diagnostic weight tensors in ``float32``."""
        # Step 1: validate 1-D non-empty inputs with matching lengths.
        if losses.ndim != 1 or loop_depths.ndim != 1:
            raise ValueError(
                f"Expected 1-D losses and loop_depths, got {losses.ndim}-D and "
                f"{loop_depths.ndim}-D."
            )
        if losses.numel() == 0 or losses.shape[0] != loop_depths.shape[0]:
            raise ValueError(
                f"losses shape {tuple(losses.shape)} and loop_depths shape "
                f"{tuple(loop_depths.shape)} must be non-empty and match."
            )
        # Step 2: compute per-element depth weights in float32 on losses.device.
        depth_list = [int(k) for k in loop_depths.detach().cpu().tolist()]
        weight_vals = self.compute_weights(depth_list, k_max=k_max)
        weights = torch.tensor(weight_vals, dtype=torch.float32, device=losses.device)  # (N,)
        # Step 3: apply element-wise scaling and reduce to scalar mean loss.
        loss_fp32 = losses.float()  # (N,)
        weighted_losses = loss_fp32 * weights  # (N,)
        loss = weighted_losses.mean()  # ()
        mean_weight = weights.mean()  # ()
        return {"loss": loss, "weights": weights, "mean_weight": mean_weight}
