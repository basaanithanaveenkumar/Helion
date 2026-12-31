"""Unit tests for RptScalingLawFitter."""

from __future__ import annotations

import pytest

from helion.evaluation.rpt_scaling_law_fitter import RptScalingLawFitter


def test_recovers_synthetic_power_law() -> None:
    fitter = RptScalingLawFitter()
    compute = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]
    true_a, true_alpha, true_p_star = 0.5, 0.4, 0.85
    scores = [true_a / (c**true_alpha) + true_p_star for c in compute]

    fit = fitter.fit(compute, scores)
    assert fit["r_squared"] > 0.99
    assert fit["asymptote"] == pytest.approx(true_p_star, abs=0.05)


@pytest.mark.parametrize(
    ("compute", "scores"),
    [
        ([0.0, 1.0, 2.0], [0.5, 0.6, 0.7]),
        ([-1.0, 1.0, 2.0], [0.5, 0.6, 0.7]),
        ([1.0, 2.0], [0.5, 0.6]),
        ([1.0, 2.0, 4.0], [0.5, 0.6]),
    ],
)
def test_validates_inputs(compute: list[float], scores: list[float]) -> None:
    fitter = RptScalingLawFitter()
    with pytest.raises(ValueError):
        fitter.fit(compute, scores)


def test_fit_splits_returns_dict_per_split() -> None:
    fitter = RptScalingLawFitter()
    compute = [1.0, 2.0, 4.0, 8.0, 16.0]
    split_scores = {
        "easy": [0.2 / (c**0.5) + 0.9 for c in compute],
        "medium": [0.3 / (c**0.4) + 0.7 for c in compute],
        "hard": [0.4 / (c**0.3) + 0.5 for c in compute],
    }

    results = fitter.fit_splits(compute, split_scores)
    assert set(results.keys()) == {"easy", "medium", "hard"}
    for split_fit in results.values():
        assert split_fit["r_squared"] > 0.99
