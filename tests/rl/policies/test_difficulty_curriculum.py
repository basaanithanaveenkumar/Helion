"""Tests for DifficultyCurriculum EMA pass-rate filtering and state persistence."""

from helion.rl.policies.difficulty_curriculum import DifficultyCurriculum


def test_difficulty_curriculum_filters_saturated_prompts() -> None:
    cur = DifficultyCurriculum(min_rate=0.1, max_rate=0.9, ema_alpha=1.0)
    cur.update("easy", 1.0)
    cur.update("hard", 0.0)
    cur.update("frontier", 0.5)

    assert cur.filter_prompts(["easy", "hard", "frontier", "unseen"]) == ["frontier", "unseen"]
    # Fallback keeps all if every prompt is saturated.
    assert cur.filter_prompts(["easy", "hard"]) == ["easy", "hard"]

    restored = DifficultyCurriculum()
    restored.load_state_dict(cur.state_dict())
    assert restored.pass_rates == cur.pass_rates
