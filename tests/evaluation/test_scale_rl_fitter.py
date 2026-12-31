"""Unit tests for ScaleRlFitter."""

from __future__ import annotations

import math

import pytest
import torch

from helion.evaluation.scale_rl_fitter import ScaleRlFitter
from helion.rl.config.scale_rl_config import ScaleRlConfig


def _sigmoid_curve(
    compute: torch.Tensor,
    *,
    r0: float,
    asymptote_a: float,
    c_mid: float,
    slope_b: float,
) -> torch.Tensor:
    """Generate synthetic ScaleRL sigmoidal pass-rate data."""
    return r0 + (asymptote_a - r0) / (1.0 + (c_mid / compute) ** slope_b)


def test_scale_rl_fitter_fits_synthetic_sigmoid_tensor() -> None:
    """Fitter accurately recovers synthetic sigmoidal parameters from tensors."""
    cfg = ScaleRlConfig(r0_min=0.05, max_fit_steps=800, fit_lr=0.05, seed=42)
    fitter = ScaleRlFitter(cfg)

    compute = torch.logspace(0.5, 4.0, steps=24, dtype=torch.float32)
    pass_rate = _sigmoid_curve(
        compute,
        r0=0.10,
        asymptote_a=0.85,
        c_mid=100.0,
        slope_b=1.2,
    )

    result = fitter.fit(compute, pass_rate)

    assert result["r_squared"] > 0.98
    assert result["mse"] < 1e-3
    assert result["r0"] >= cfg.r0_min
    assert result["asymptote_a"] == pytest.approx(0.85, abs=0.05)
    assert result["c_mid"] == pytest.approx(100.0, rel=0.25)


def test_scale_rl_fitter_accepts_python_lists() -> None:
    """Fitter accepts plain Python lists of floats."""
    fitter = ScaleRlFitter(ScaleRlConfig(max_fit_steps=600, fit_lr=0.05, seed=7))
    compute = [5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1000.0, 2500.0]
    pass_rate = [
        float(
            0.05 + (0.80 - 0.05) / (1.0 + (120.0 / c) ** 1.1)
        )
        for c in compute
    ]

    result = fitter.fit(compute, pass_rate)
    assert result["r_squared"] > 0.98
    assert result["mse"] < 1e-3


def test_scale_rl_fitter_enforces_r0_min() -> None:
    """Fitted r0 respects config.r0_min lower bound."""
    cfg = ScaleRlConfig(r0_min=0.20, max_fit_steps=400, fit_lr=0.05, seed=42)
    fitter = ScaleRlFitter(cfg)
    compute = torch.logspace(0.5, 3.5, steps=16, dtype=torch.float32)
    pass_rate = _sigmoid_curve(
        compute,
        r0=0.05,
        asymptote_a=0.80,
        c_mid=80.0,
        slope_b=1.0,
    )

    result = fitter.fit(compute, pass_rate)
    assert result["r0"] >= cfg.r0_min - 1e-7


@pytest.mark.parametrize(
    ("compute", "pass_rate"),
    [
        ([1.0, 2.0, 3.0, 4.0], [0.1, 0.2, 0.3]),  # mismatched lengths
        ([1.0, 2.0, 3.0], [0.1, 0.2, 0.3]),  # fewer than 4 points
        ([0.0, 2.0, 3.0, 4.0], [0.1, 0.2, 0.3, 0.4]),  # C == 0
        ([-1.0, 2.0, 3.0, 4.0], [0.1, 0.2, 0.3, 0.4]),  # C < 0
        ([1.0, 2.0, 3.0, 4.0], [-0.1, 0.2, 0.3, 0.4]),  # pass_rate < 0
        ([1.0, 2.0, 3.0, 4.0], [0.1, 0.2, 0.3, 1.1]),  # pass_rate > 1
        ([True, False, True, True], [0.1, 0.2, 0.3, 0.4]),  # bool compute list
        ([1.0, 2.0, 3.0, 4.0], [True, False, True, False]),  # bool pass_rate list
        (torch.tensor([True, True, True, True]), torch.tensor([0.1, 0.2, 0.3, 0.4])),
        ([1.0, math.nan, 3.0, 4.0], [0.1, 0.2, 0.3, 0.4]),  # NaN
        ([1.0, math.inf, 3.0, 4.0], [0.1, 0.2, 0.3, 0.4]),  # Inf
        ([1.0, 2.0, 3.0, 4.0], [0.1, math.nan, 0.3, 0.4]),  # NaN pass_rate
        (torch.ones((2, 4)), torch.full((2, 4), 0.5)),  # non-1D tensors
    ],
)
def test_scale_rl_fitter_rejects_invalid_inputs(
    compute: object,
    pass_rate: object,
) -> None:
    """Invalid fit inputs raise ValueError."""
    fitter = ScaleRlFitter()
    with pytest.raises(ValueError):
        fitter.fit(compute, pass_rate)  # type: ignore[arg-type]


def test_scale_rl_fitter_predict_lifecycle_and_explicit_params() -> None:
    """predict() requires fit() unless explicit params are given, and rejects C <= 0."""
    fitter = ScaleRlFitter(ScaleRlConfig(max_fit_steps=600, fit_lr=0.05, seed=42))

    with pytest.raises(RuntimeError):
        fitter.predict([10.0, 100.0])

    explicit_params = {
        "r0": 0.1,
        "asymptote_a": 0.9,
        "c_mid": 100.0,
        "slope_b": 1.0,
    }
    pred_explicit = fitter.predict([100.0], params=explicit_params)
    assert float(pred_explicit[0]) == pytest.approx(0.5, abs=1e-5)

    with pytest.raises(ValueError):
        fitter.predict([0.0, 10.0], params=explicit_params)

    compute = torch.logspace(0.5, 4.0, steps=20, dtype=torch.float32)
    pass_rate = _sigmoid_curve(
        compute,
        r0=0.1,
        asymptote_a=0.85,
        c_mid=100.0,
        slope_b=1.2,
    )
    fitter.fit(compute, pass_rate)
    preds = fitter.predict(compute)
    assert preds.shape == compute.shape
    assert torch.allclose(preds, pass_rate, atol=0.05)

    with pytest.raises(ValueError):
        fitter.predict([-5.0, 10.0])


def test_scale_rl_fitter_compare_algorithms_ranking_and_empty_rejection() -> None:
    """compare_algorithms ranks by descending asymptote_a, then ascending c_mid."""
    fitter = ScaleRlFitter(ScaleRlConfig(max_fit_steps=700, fit_lr=0.05, seed=42))
    compute = torch.logspace(0.5, 4.0, steps=24, dtype=torch.float32)

    runs = {
        "algo_low_a": (
            compute,
            _sigmoid_curve(compute, r0=0.05, asymptote_a=0.60, c_mid=50.0, slope_b=1.1),
        ),
        "algo_high_a_slow": (
            compute,
            _sigmoid_curve(compute, r0=0.05, asymptote_a=0.85, c_mid=300.0, slope_b=1.1),
        ),
        "algo_high_a_fast": (
            compute,
            _sigmoid_curve(compute, r0=0.05, asymptote_a=0.85, c_mid=40.0, slope_b=1.1),
        ),
    }

    ranked = fitter.compare_algorithms(runs)
    assert len(ranked) == 3
    names = [entry["algorithm"] for entry in ranked]
    assert names[0] == "algo_high_a_fast"
    assert names[-1] == "algo_low_a"
    assert ranked[0]["asymptote_a"] >= ranked[2]["asymptote_a"]

    with pytest.raises(ValueError):
        fitter.compare_algorithms({})
