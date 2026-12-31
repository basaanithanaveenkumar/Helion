"""Domain router dispatching verifiable tasks to binary ORMs and open-ended tasks to GenRM."""

from typing import Any

from helion.rl.config.hybrid_reward_config import HybridRewardConfig
from helion.rl.rewards.code_execution_reward import CodeExecutionReward
from helion.rl.rewards.format_validator_reward import FormatValidatorReward
from helion.rl.rewards.math_symbolic_reward import MathSymbolicReward
from helion.rl.rewards.rubric_judge_reward import RubricJudgeReward

VERIFIABLE_DOMAINS = frozenset({"math", "code", "format"})
OPEN_ENDED_DOMAINS = frozenset({"chat", "creative", "safety"})


class HybridRewardRouter:
    """Routes math/code/format to strict binary ORM (KL=0) and chat/safety to rubric GenRM."""

    def __init__(
        self,
        config: HybridRewardConfig | None = None,
        math_reward: MathSymbolicReward | None = None,
        code_reward: CodeExecutionReward | None = None,
        format_reward: FormatValidatorReward | None = None,
        rubric_reward: RubricJudgeReward | None = None,
    ) -> None:
        """Assemble domain verifiers from ``HybridRewardConfig`` or injected overrides."""
        self.config = config or HybridRewardConfig()
        self.math_reward = math_reward or MathSymbolicReward()
        self.code_reward = code_reward or CodeExecutionReward(
            timeout_sec=self.config.code_timeout_sec
        )
        self.format_reward = format_reward or FormatValidatorReward()
        self.rubric_reward = rubric_reward or RubricJudgeReward(
            rubric_weights=self.config.rubric_weights
        )

    def _score_verifiable(
        self, domain: str, response: str, reference: str | None
    ) -> dict[str, Any]:
        """Score a verifiable domain rollout with strict binary ORM and optional format gate."""
        format_ok = True
        if domain == "format":
            raw_reward = self.format_reward.score(response, reference)
            format_ok = raw_reward == 1.0
            breakdown: dict[str, Any] = {"format_score": raw_reward}
        elif domain == "math":
            if reference is None:
                raise ValueError("Math domain requires a reference answer.")
            format_ok = self.format_reward.score(response) == 1.0
            raw_reward = self.math_reward.score(response, reference)
            breakdown = {"math_score": raw_reward, "format_ok": format_ok}
        else:
            if reference is None:
                raise ValueError("Code domain requires reference test_code.")
            format_ok = bool(self.code_reward.extract_code(response))
            detail = self.code_reward.score_detailed(response, reference)
            raw_reward = float(detail["reward"])
            breakdown = detail
        if self.config.require_format and domain == "math" and not format_ok:
            final_reward = 0.0
        elif raw_reward >= 1.0:
            final_reward = 1.0
        else:
            final_reward = 0.0 if self.config.strict_binary_verifiable else raw_reward
        return {
            "reward": final_reward,
            "domain": domain,
            "is_verifiable": True,
            "format_ok": format_ok,
            "recommended_kl_beta": 0.0,
            "breakdown": breakdown,
        }

    def score(
        self,
        domain: str,
        prompt: str,
        response: str,
        reference: str | None = None,
    ) -> dict[str, Any]:
        """Route one rollout and return reward, domain, is_verifiable, format_ok, kl, breakdown."""
        normalized = domain.strip().lower()
        if normalized in VERIFIABLE_DOMAINS:
            return self._score_verifiable(normalized, response, reference)
        if normalized in OPEN_ENDED_DOMAINS:
            detail = self.rubric_reward.score_detailed(prompt, response)
            return {
                "reward": float(detail["reward"]),
                "domain": normalized,
                "is_verifiable": False,
                "format_ok": True,
                "recommended_kl_beta": self.config.open_ended_kl_beta,
                "breakdown": detail["criteria"],
            }
        raise ValueError(
            f"Unknown reward domain {domain!r}; expected one of "
            f"{sorted(VERIFIABLE_DOMAINS | OPEN_ENDED_DOMAINS)}."
        )

    def score_batch(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Route a batch of item dicts containing domain, prompt, response, and optional ref."""
        return [
            self.score(
                domain=item["domain"],
                prompt=item["prompt"],
                response=item["response"],
                reference=item.get("reference"),
            )
            for item in items
        ]
