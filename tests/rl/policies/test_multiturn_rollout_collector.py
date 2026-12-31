"""Unit tests for MultiturnRolloutCollector Search-R1 observation masking."""

from typing import Any

import pytest

from helion.rl.config.agentic_rl_config import AgenticRlConfig
from helion.rl.policies.multiturn_rollout_collector import MultiturnRolloutCollector
from helion.rl.policies.search_tool_environment import SearchToolEnvironment

CORPUS = [
    {"title": "Python", "text": "Python was created by Guido van Rossum."},
    {"title": "PyTorch", "text": "PyTorch is an open-source deep learning library."},
]


def _two_turn_policy(history: list[dict[str, Any]], turn: int) -> str:
    """Fake policy calling <tool_call> on turn 0 and <answer> on turn 1."""
    if turn == 0:
        return "<think>Let me search.</think><tool_call>Python creator</tool_call>"
    return "<think>Found it.</think><answer>Guido van Rossum</answer>"


def test_collect_episode_masks_observation_segments() -> None:
    """Requirement: Actions have loss_mask=1.0 and observations have loss_mask=0.0."""
    cfg = AgenticRlConfig(group_size=4, max_turns=4, mask_observation_tokens=True)
    collector = MultiturnRolloutCollector(
        env_factory=lambda: SearchToolEnvironment(corpus=CORPUS, config=cfg, top_k=1),
        config=cfg,
    )
    task = {"prompt": "Who created Python?", "answer": "Guido van Rossum"}
    rollout = collector.collect_episode(task=task, policy_fn=_two_turn_policy)

    expected_keys = {
        "segments",
        "action_mask",
        "obs_masked_frac",
        "num_turns",
        "tool_calls",
        "reward",
        "done",
    }
    assert expected_keys.issubset(set(rollout.keys()))
    assert rollout["num_turns"] == 2
    assert rollout["tool_calls"] == 1
    assert rollout["reward"] == pytest.approx(1.0)
    assert rollout["done"] is True
    assert 0.0 < rollout["obs_masked_frac"] <= 1.0

    segments = rollout["segments"]
    assert len(segments) >= 3
    has_action = False
    has_obs = False
    for seg in segments:
        text = str(seg.get("text", ""))
        mask = float(seg["loss_mask"])
        if "<tool_response>" in text:
            has_obs = True
            assert mask == 0.0
        elif "<tool_call>" in text or "<answer>" in text or "<think>" in text:
            has_action = True
            assert mask == 1.0
    assert has_action and has_obs


def test_collect_episode_unmasked_observations_sets_zero_masked_frac() -> None:
    """Requirement: obs_masked_frac is 0.0 when mask_observation_tokens=False."""
    cfg = AgenticRlConfig(group_size=2, max_turns=4, mask_observation_tokens=False)
    collector = MultiturnRolloutCollector(
        env_factory=lambda: SearchToolEnvironment(corpus=CORPUS, config=cfg, top_k=1),
        config=cfg,
    )
    task = {"prompt": "Who created Python?", "answer": "Guido van Rossum"}
    rollout = collector.collect_episode(task=task, policy_fn=_two_turn_policy)
    assert rollout["obs_masked_frac"] == pytest.approx(0.0)


def test_collect_group_returns_group_size_episodes() -> None:
    """Requirement: collect_group returns exactly config.group_size episodes."""
    cfg = AgenticRlConfig(group_size=3, max_turns=4, mask_observation_tokens=True)
    collector = MultiturnRolloutCollector(
        env_factory=lambda: SearchToolEnvironment(corpus=CORPUS, config=cfg, top_k=1),
        config=cfg,
    )
    task = {"prompt": "Who created Python?", "answer": "Guido van Rossum"}
    group = collector.collect_group(task=task, policy_fn=_two_turn_policy)
    assert len(group) == 3
    assert all(ep["reward"] == pytest.approx(1.0) for ep in group)
