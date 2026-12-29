"""Verifiable exact-match reward for RLVR math/code/short-answer rollouts."""

import re

_WS_RE = re.compile(r"\s+")


class ExactMatchReward:
    """Scores predictions with 1.0 on normalized exact match against reference, else 0.0."""

    @staticmethod
    def normalize(text: str) -> str:
        """Strip outer whitespace and collapse internal runs for stable comparison."""
        return _WS_RE.sub(" ", text.strip())

    def score(self, prediction: str, reference: str) -> float:
        """Return 1.0 if normalized ``prediction`` equals ``reference``, else 0.0."""
        return 1.0 if self.normalize(prediction) == self.normalize(reference) else 0.0

    def score_batch(self, predictions: list[str], references: list[str]) -> list[float]:
        """Score aligned lists of predictions and reference answers."""
        if len(predictions) != len(references):
            raise ValueError(
                f"Length mismatch: {len(predictions)} predictions vs {len(references)} references."
            )
        return [self.score(p, r) for p, r in zip(predictions, references, strict=True)]
