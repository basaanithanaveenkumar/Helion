"""Unit tests for RptPromptFormatter."""

from __future__ import annotations

import pytest

from helion.rl.policies.rpt_prompt_formatter import RptPromptFormatter


def test_all_seven_templates_exist_and_format_prompt() -> None:
    expected_keys = {f"v{i}" for i in range(7)}
    assert expected_keys.issubset(set(RptPromptFormatter.TEMPLATES.keys()))

    context = "The capital of France is"
    for name in sorted(expected_keys):
        formatter = RptPromptFormatter(template=name)
        prompt = formatter.format_prompt(context)
        assert context in prompt
        assert "<think>" in prompt
        assert r"\boxed" in prompt


def test_invalid_template_raises_value_error() -> None:
    with pytest.raises(ValueError, match="v7"):
        RptPromptFormatter(template="v7")


def test_extract_prediction_basic_and_nested_braces() -> None:
    formatter = RptPromptFormatter()

    pred, valid = formatter.extract_prediction("<think>reason</think> \\boxed{Paris}")
    assert (pred, valid) == ("Paris", True)

    pred, valid = formatter.extract_prediction(r"</think> \boxed{\frac{1}{2}}")
    assert (pred, valid) == (r"\frac{1}{2}", True)

    pred, valid = formatter.extract_prediction(r"</think> \boxed{a^{b_{1}}}")
    assert (pred, valid) == ("a^{b_{1}}", True)


def test_extract_prediction_uses_last_boxed_after_last_think_close() -> None:
    formatter = RptPromptFormatter()

    response = (
        r"<think>draft \boxed{wrong1}</think> "
        r"more \boxed{wrong2} "
        r"</think> first \boxed{wrong3} final \boxed{right}"
    )
    pred, valid = formatter.extract_prediction(response)
    assert (pred, valid) == ("right", True)

    before_only = r"<think>\boxed{wrong}</think> no boxed answer here"
    assert formatter.extract_prediction(before_only) == (None, False)


def test_extract_prediction_require_think_close_flag() -> None:
    formatter = RptPromptFormatter()
    response = r"No think tag here \boxed{42}"

    assert formatter.extract_prediction(response, require_think_close=True) == (None, False)
    assert formatter.extract_prediction(response, require_think_close=False) == ("42", True)


def test_extract_prediction_unbalanced_and_empty_boxed() -> None:
    formatter = RptPromptFormatter()

    assert formatter.extract_prediction(r"</think> \boxed{abc") == (None, False)
    assert formatter.extract_prediction(r"</think> \boxed{}") == ("", True)
