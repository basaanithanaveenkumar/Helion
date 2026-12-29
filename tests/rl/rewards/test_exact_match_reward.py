"""Tests for ExactMatchReward normalization and batch scoring."""

from helion.rl.rewards.exact_match_reward import ExactMatchReward


def test_exact_match_reward_scores_normalized_pairs() -> None:
    reward = ExactMatchReward()
    assert reward.score("  42\n ", "42") == 1.0
    assert reward.score("x  +  1", "x + 1") == 1.0
    assert reward.score("41", "42") == 0.0
    assert reward.score_batch(["1", "2"], ["1", "3"]) == [1.0, 0.0]
