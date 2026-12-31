"""Multi-turn rollout collector building Search-R1 observation-masked token segments."""

from collections.abc import Callable
from typing import Any

from helion.rl.config.agentic_rl_config import AgenticRlConfig
from helion.rl.policies.agent_environment import AgentEnvironment


def _count_words(text: str) -> int:
    """Count whitespace-delimited tokens for lightweight masking statistics."""
    return len(text.split())


class MultiturnRolloutCollector:
    """Runs ``G`` multi-turn interleaved episodes and records ``loss_mask`` per segment."""

    def __init__(
        self,
        env_factory: Callable[[], AgentEnvironment],
        config: AgenticRlConfig,
    ) -> None:
        """Bind an environment factory and ``AgenticRlConfig``."""
        self.env_factory = env_factory
        self.config = config

    def collect_episode(
        self,
        task: dict[str, Any],
        policy_fn: Callable[[list[dict[str, Any]], int], str],
    ) -> dict[str, Any]:
        """Run one multi-turn episode and return masked segments and episode stats."""
        env = self.env_factory()
        prompt = env.reset(task)
        segments: list[dict[str, Any]] = [
            {"role": "prompt", "text": prompt, "loss_mask": 0.0}
        ]
        tool_calls = 0
        num_turns = 0
        done = False
        obs_mask = 0.0 if self.config.mask_observation_tokens else 1.0

        while not done and num_turns < self.config.max_turns:
            action = policy_fn(segments, num_turns)
            segments.append({"role": "assistant", "text": action, "loss_mask": 1.0})
            obs, done, info = env.step(action)
            num_turns += 1
            if info.get("tool_called", False):
                tool_calls += 1
            if obs:
                segments.append({"role": "observation", "text": obs, "loss_mask": obs_mask})

        reward = float(env.verify())
        action_mask = [float(seg["loss_mask"]) for seg in segments]
        obs_masked_frac = self._compute_obs_masked_frac(segments)
        return {
            "segments": segments,
            "action_mask": action_mask,
            "obs_masked_frac": obs_masked_frac,
            "num_turns": num_turns,
            "tool_calls": tool_calls,
            "reward": reward,
            "done": done,
        }

    def _compute_obs_masked_frac(self, segments: list[dict[str, Any]]) -> float:
        """Fraction of non-prompt tokens whose ``loss_mask`` is ``0.0``."""
        total = 0
        masked = 0
        for seg in segments:
            if seg["role"] == "prompt":
                continue
            count = _count_words(str(seg["text"]))
            total += count
            if float(seg["loss_mask"]) == 0.0:
                masked += count
        return (masked / total) if total > 0 else 0.0

    def collect_group(
        self,
        task: dict[str, Any],
        policy_fn: Callable[[list[dict[str, Any]], int], str],
    ) -> list[dict[str, Any]]:
        """Collect ``config.group_size`` episodes for ``task``."""
        return [self.collect_episode(task, policy_fn) for _ in range(self.config.group_size)]
