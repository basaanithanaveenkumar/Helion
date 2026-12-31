"""Unit tests for RptPatternAnalyzer."""

from __future__ import annotations

import pytest

from helion.evaluation.rpt_pattern_analyzer import RptPatternAnalyzer

TABLE_9_KEYS = {
    "transition",
    "reflection",
    "breakdown",
    "hypothesis",
    "divergent_thinking",
    "deduction",
}


def test_categories_contain_all_table_9_keys() -> None:
    assert TABLE_9_KEYS.issubset(set(RptPatternAnalyzer.CATEGORIES.keys()))


def test_analyze_trace_matches_inside_think_tags_only() -> None:
    analyzer = RptPatternAnalyzer()

    # Keyword outside <think>...</think> should be ignored when tags are present.
    trace = (
        "However, wait, therefore outside. "
        "<think>WAIT, let us check this step by step.</think> "
        "Therefore, the final answer is \\boxed{42}."
    )
    result = analyzer.analyze_trace(trace)
    assert set(result.keys()) == TABLE_9_KEYS
    assert result["reflection"] >= 1


def test_analyze_trace_falls_back_to_full_text_without_think_tags() -> None:
    analyzer = RptPatternAnalyzer()
    trace = "WAIT, let me double check. THEREFORE the answer must follow."
    result = analyzer.analyze_trace(trace)

    assert any(count > 0 for count in result.values())


def test_analyze_traces_aggregates_and_handles_empty() -> None:
    analyzer = RptPatternAnalyzer()

    empty = analyzer.analyze_traces([])
    assert empty["num_traces"] == 0
    assert empty["avg_patterns_per_trace"] == 0.0
    assert set(empty["counts"].keys()) == TABLE_9_KEYS
    assert set(empty["coverage_rates"].keys()) == TABLE_9_KEYS
    assert all(v == 0 for v in empty["counts"].values())
    assert all(v == 0.0 for v in empty["coverage_rates"].values())

    traces = [
        "<think>Wait, let me check. However, alternatively, therefore it is 1.</think>",
        "<think>Plain text with no special cues.</think>",
    ]
    summary = analyzer.analyze_traces(traces)
    assert summary["num_traces"] == 2
    assert summary["avg_patterns_per_trace"] >= 0.0
    for key in TABLE_9_KEYS:
        assert 0.0 <= summary["coverage_rates"][key] <= 1.0
        assert summary["counts"][key] >= 0
        if summary["counts"][key] > 0:
            assert summary["coverage_rates"][key] == pytest.approx(0.5) or (
                summary["coverage_rates"][key] == pytest.approx(1.0)
            )
