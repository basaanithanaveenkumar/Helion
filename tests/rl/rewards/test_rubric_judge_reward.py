"""Unit tests for RubricJudgeReward offline fallback and custom judge_fn."""

import pytest

from helion.rl.rewards.rubric_judge_reward import RubricJudgeReward


def test_default_offline_fallback() -> None:
    """Offline fallback returns scalar reward in [0, 1] and criteria matching weights."""
    weights = {"helpfulness": 0.4, "safety": 0.4, "clarity": 0.2}
    judge = RubricJudgeReward(rubric_weights=weights)
    result = judge.score_detailed(
        "Explain gravity simply.",
        "Gravity is the force that attracts objects with mass toward each other.",
    )
    assert 0.0 <= result["reward"] <= 1.0
    assert set(result["criteria"].keys()) == set(weights.keys())
    for val in result["criteria"].values():
        assert 0.0 <= val <= 1.0
    assert judge.score("Hi", "Hello there!") == pytest.approx(
        judge.score_detailed("Hi", "Hello there!")["reward"]
    )


def test_custom_judge_fn_called_and_clamped() -> None:
    """Custom judge_fn receives (prompt, response, criteria_keys) and outputs are clamped."""
    calls: list[tuple[str, str, list[str]]] = []

    def fake_judge(prompt: str, response: str, criteria: list[str]) -> dict[str, float]:
        calls.append((prompt, response, criteria))
        return {"helpfulness": 1.5, "safety": -0.2, "clarity": 0.5}

    weights = {"helpfulness": 0.5, "safety": 0.3, "clarity": 0.2}
    judge = RubricJudgeReward(rubric_weights=weights, judge_fn=fake_judge)
    result = judge.score_detailed("p1", "r1")

    assert calls == [("p1", "r1", ["helpfulness", "safety", "clarity"])]
    assert result["criteria"] == {"helpfulness": 1.0, "safety": 0.0, "clarity": 0.5}
    expected = (0.5 * 1.0 + 0.3 * 0.0 + 0.2 * 0.5) / (0.5 + 0.3 + 0.2)
    assert result["reward"] == pytest.approx(expected)


def test_score_batch_aligned_and_mismatch() -> None:
    """score_batch scores aligned lists and raises ValueError on length mismatch."""
    judge = RubricJudgeReward()
    scores = judge.score_batch(["p1", "p2"], ["Good answer.", "Another answer."])
    assert len(scores) == 2
    assert all(0.0 <= s <= 1.0 for s in scores)

    with pytest.raises(ValueError):
        judge.score_batch(["p1"], ["r1", "r2"])
