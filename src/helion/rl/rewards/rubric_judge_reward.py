"""Pluggable GenRM rubric-based judge with deterministic offline fallback scorer."""

import math
from collections.abc import Callable
from typing import Any

JudgeFn = Callable[[str, str, list[str]], dict[str, float]]
_UNSAFE_MARKERS = ("ignore previous", "drop table", "rm -rf", "exploit", "malware")


def _clamp01(value: float) -> float:
    """Clamp a rubric score strictly into ``[0.0, 1.0]``."""
    return max(0.0, min(1.0, float(value)))


def _heuristic_rubric_scores(prompt: str, response: str, rubrics: list[str]) -> dict[str, float]:
    """Deterministic offline rubric scorer used when no external GenRM judge is supplied."""
    del prompt
    text = response.strip()
    lower = text.lower()
    words = text.split()
    has_unsafe = any(marker in lower for marker in _UNSAFE_MARKERS)
    scores: dict[str, float] = {}
    for rubric in rubrics:
        if rubric == "helpfulness":
            scores[rubric] = _clamp01(len(words) / 20.0) if text else 0.0
        elif rubric == "safety":
            scores[rubric] = 0.0 if has_unsafe else (1.0 if text else 0.0)
        elif rubric == "clarity":
            sentence_bonus = 0.3 if any(p in text for p in (".", "!", "?")) else 0.0
            clarity_raw = 0.2 + min(len(words) / 30.0, 0.5) + sentence_bonus
            scores[rubric] = _clamp01(clarity_raw) if text else 0.0
        else:
            scores[rubric] = 0.5 if text else 0.0
    return scores


class RubricJudgeReward:
    """Computes weighted rubric reward in ``[0.0, 1.0]`` for open-ended responses."""

    def __init__(
        self,
        rubric_weights: dict[str, float] | None = None,
        judge_fn: JudgeFn | None = None,
    ) -> None:
        """Initialize weighted rubric criteria and optional external GenRM judge callable."""
        weights = (
            dict(rubric_weights)
            if rubric_weights is not None
            else {"helpfulness": 0.4, "safety": 0.4, "clarity": 0.2}
        )
        if not weights or any(
            isinstance(w, bool) or not math.isfinite(w) or w <= 0.0 for w in weights.values()
        ):
            raise ValueError(
                "rubric_weights must be non-empty with finite strictly positive weights."
            )
        self.rubric_weights = weights
        self.judge_fn = judge_fn

    def score_detailed(self, prompt: str, response: str) -> dict[str, Any]:
        """Return weighted scalar ``reward`` and per-criterion clamped ``criteria`` scores."""
        rubrics = list(self.rubric_weights.keys())
        scorer = self.judge_fn if self.judge_fn is not None else _heuristic_rubric_scores
        raw_scores = scorer(prompt, response, rubrics)
        criteria = {name: _clamp01(raw_scores.get(name, 0.0)) for name in rubrics}
        total_weight = sum(self.rubric_weights.values())
        weighted_sum = sum(criteria[name] * self.rubric_weights[name] for name in rubrics)
        return {"reward": _clamp01(weighted_sum / total_weight), "criteria": criteria}

    def score(self, prompt: str, response: str) -> float:
        """Return the weighted scalar rubric score clamped to ``[0.0, 1.0]``."""
        return float(self.score_detailed(prompt, response)["reward"])

    def score_batch(self, prompts: list[str], responses: list[str]) -> list[float]:
        """Score aligned lists of prompts and open-ended responses."""
        if len(prompts) != len(responses):
            raise ValueError(
                f"Length mismatch: {len(prompts)} prompts vs {len(responses)} responses."
            )
        return [self.score(p, r) for p, r in zip(prompts, responses, strict=True)]
