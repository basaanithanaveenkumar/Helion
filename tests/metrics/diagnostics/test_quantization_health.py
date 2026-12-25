"""Unit tests for QuantizationHealth probe metric."""

import torch

from helion.core.registry import METRICS
from helion.metrics.diagnostics.quantization_health import QuantizationHealth


def test_quantization_health_measures_error_saturation_underflow_and_cosine() -> None:
    """Computes relative error, saturation/underflow fractions, and BF16 grad cosine."""
    assert METRICS.get("quantization_health") is QuantizationHealth
    m = QuantizationHealth()
    ref = torch.tensor([0.0, 1.0, 10.0, 500.0])
    quant = torch.tensor([0.0, 0.0, 10.0, 448.0])
    g_ref = torch.tensor([1.0, 0.0, 0.0])
    g_q = torch.tensor([1.0, 0.0, 0.0])
    m.update({"quant_ref": ref, "quant_val": quant, "quant_max": 448.0,
              "grad_bf16": g_ref, "grad_quant": g_q})
    out = m.compute()
    assert out["quant/rel_error"] > 0.0
    assert out["quant/saturation_frac"] == 0.25
    assert out["quant/underflow_frac"] == 0.25
    assert abs(out["quant/grad_cosine_vs_bf16"] - 1.0) < 1e-6
    m.reset()
    assert m.compute() == {}
