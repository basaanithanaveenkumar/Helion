"""Unit tests for FormatValidatorReward reasoning and answer-format checks."""

import pytest

from helion.rl.rewards.format_validator_reward import FormatValidatorReward


def test_valid_boxed_answer_tag_and_tool_call() -> None:
    """Valid <think>...</think> paired with each supported answer format scores 1.0."""
    boxed = FormatValidatorReward(answer_format="boxed")
    assert boxed.score(r"<think>Step 1: compute.</think>\boxed{42}") == 1.0

    answer_tag = FormatValidatorReward(answer_format="answer_tag")
    assert answer_tag.score("<think>Reasoning.</think><answer>42</answer>") == 1.0

    tool_call = FormatValidatorReward(answer_format="tool_call_json")
    valid_tool = (
        '<think>Call calc.</think><tool_call>{"name": "calc", "args": {"x": 1}}</tool_call>'
    )
    assert tool_call.score(valid_tool) == 1.0


def test_invalid_formats_score_zero() -> None:
    """Invalid JSON, missing think tags, reversed tags, and empty think score 0.0."""
    tool_call = FormatValidatorReward(answer_format="tool_call_json")
    assert tool_call.score("<think>Bad JSON.</think><tool_call>{not json}</tool_call>") == 0.0

    boxed = FormatValidatorReward(answer_format="boxed", require_non_empty_think=True)
    assert boxed.score(r"\boxed{42}") == 0.0
    assert boxed.score(r"</think>Reversed<think>\boxed{42}") == 0.0
    assert boxed.score(r"<think></think>\boxed{42}") == 0.0
    assert boxed.score(r"<think>   </think>\boxed{42}") == 0.0


def test_empty_think_allowed_when_configured() -> None:
    """Empty <think></think> scores 1.0 when require_non_empty_think=False."""
    boxed = FormatValidatorReward(answer_format="boxed", require_non_empty_think=False)
    assert boxed.score(r"<think></think>\boxed{42}") == 1.0


def test_score_batch_and_length_mismatch() -> None:
    """score_batch evaluates all responses and raises ValueError on reference mismatch."""
    validator = FormatValidatorReward(answer_format="boxed")
    scores = validator.score_batch(
        [r"<think>ok</think>\boxed{1}", r"\boxed{1}"],
        references=[None, None],
    )
    assert scores == [1.0, 0.0]

    with pytest.raises(ValueError):
        validator.score_batch([r"<think>ok</think>\boxed{1}"], references=[None, None])
