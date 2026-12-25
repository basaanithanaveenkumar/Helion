"""Quantization error, saturation, underflow, and BF16 gradient cosine metric."""

from typing import Any

import torch.nn.functional as F
from torch import Tensor

from helion.core.interfaces.metric import Metric
from helion.core.registry import METRICS


@METRICS.register("quantization_health")
class QuantizationHealth(Metric):
    """Tracks FP8/FP4 quantization fidelity relative to a BF16/FP32 reference."""

    def __init__(self) -> None:
        """Initialize empty latest measurement dictionary."""
        self._latest: dict[str, float] = {}

    def reset(self) -> None:
        """Clear accumulated quantization measurements."""
        self._latest.clear()

    @staticmethod
    def measure_tensor(
        ref: Tensor, quant: Tensor, max_val: float, min_normal: float = 0.0
    ) -> dict[str, float]:
        """Compute rel error, saturation fraction, and underflow fraction for one tensor pair."""
        r_f, q_f = ref.detach().float(), quant.detach().float()
        rel_err = float((r_f - q_f).norm() / r_f.norm().clamp_min(1e-12))
        sat_frac = float((q_f.abs() >= max_val).float().mean().item())
        under_frac = float(((r_f != 0) & (q_f == 0)).float().mean().item())
        if min_normal > 0.0:
            under_frac = float(((r_f.abs() > 0) & (r_f.abs() < min_normal)).float().mean().item())
        return {
            "quant/rel_error": rel_err,
            "quant/saturation_frac": sat_frac,
            "quant/underflow_frac": under_frac,
        }

    def update(self, batch_outputs: dict[str, Any]) -> None:
        """Consume optional ``quant_ref``, ``quant_val``, ``quant_max``, and grad cosine pairs."""
        ref, val = batch_outputs.get("quant_ref"), batch_outputs.get("quant_val")
        if isinstance(ref, Tensor) and isinstance(val, Tensor):
            max_v = float(batch_outputs.get("quant_max", 448.0))
            self._latest.update(self.measure_tensor(ref, val, max_v))
        g_ref, g_q = batch_outputs.get("grad_bf16"), batch_outputs.get("grad_quant")
        if isinstance(g_ref, Tensor) and isinstance(g_q, Tensor):
            cos = F.cosine_similarity(
                g_ref.detach().float().reshape(1, -1),
                g_q.detach().float().reshape(1, -1),
            ).item()
            self._latest["quant/grad_cosine_vs_bf16"] = float(cos)

    def compute(self) -> dict[str, float]:
        """Return latest quantization probe scalars."""
        return dict(self._latest)
