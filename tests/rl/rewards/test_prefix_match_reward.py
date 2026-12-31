"""Unit tests for PrefixMatchReward."""

from __future__ import annotations

import pytest

from helion.rl.rewards.prefix_match_reward import PrefixMatchReward


def test_invalid_mode_raises_value_error() -> None:
    with pytest.raises(ValueError):
        PrefixMatchReward(mode="invalid_mode")


def test_prefix_match_exact_token_boundaries() -> None:
    reward = PrefixMatchReward(mode="prefix_match")
    gt_tokens = ["inter", "national"]

    assert reward.score("inter", gt_tokens) == 1.0
    assert reward.score("international", gt_tokens) == 1.0
    assert reward.score("int", gt_tokens) == 0.0
    assert reward.score("interx", gt_tokens) == 0.0
    assert reward.score("", gt_tokens) == 0.0
    assert reward.score(None, gt_tokens) == 0.0
    assert reward.score("inter", []) == 0.0


def test_prefix_match_multibyte_utf8_boundaries() -> None:
    reward = PrefixMatchReward(mode="prefix_match")

    assert reward.score("caf", ["caf", "é"]) == 1.0
    assert reward.score("café", ["caf", "é"]) == 1.0
    assert reward.score("ca", ["caf", "é"]) == 0.0

    assert reward.score("🚀", ["🚀", "🔥"]) == 1.0
    assert reward.score("🚀🔥", ["🚀", "🔥"]) == 1.0
    assert reward.score("🔥", ["🚀", "🔥"]) == 0.0


def test_first_token_mode() -> None:
    reward = PrefixMatchReward(mode="first_token")
    gt_tokens = ["inter", "national"]

    assert reward.score("inter", gt_tokens) == 1.0
    assert reward.score("international", gt_tokens) == 0.0
    assert reward.score("int", gt_tokens) == 0.0
    assert reward.score("", gt_tokens) == 0.0
    assert reward.score(None, gt_tokens) == 0.0


def test_dense_mode() -> None:
    reward = PrefixMatchReward(mode="dense")
    gt_tokens = ["inter", "national"]

    assert reward.score("int", gt_tokens) == pytest.approx(3.0 / 13.0)
    assert reward.score("inter", gt_tokens) == pytest.approx(5.0 / 13.0)
    assert reward.score("international", gt_tokens) == pytest.approx(1.0)
    assert reward.score("", gt_tokens) == 0.0
    assert reward.score(None, gt_tokens) == 0.0


def test_conditional_dense_mode() -> None:
    reward = PrefixMatchReward(mode="conditional_dense")
    gt_tokens = ["inter", "national"]

    assert reward.score("inter", gt_tokens) == pytest.approx(5.0 / 13.0)
    assert reward.score("int", gt_tokens) == 0.0
    assert reward.score("international", gt_tokens) == pytest.approx(1.0)
    assert reward.score(None, gt_tokens) == 0.0


def test_score_group_returns_aligned_floats() -> None:
    reward = PrefixMatchReward(mode="prefix_match")
    gt_tokens = ["inter", "national"]
    predictions: list[str | None] = ["inter", "int", "international", None, ""]

    scores = reward.score_group(predictions, gt_tokens)
    assert scores == [1.0, 0.0, 1.0, 0.0, 0.0]
