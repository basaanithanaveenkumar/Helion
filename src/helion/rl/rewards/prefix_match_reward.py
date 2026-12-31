"""Exact byte-boundary prefix matching reward and Appendix A variants for RPT."""

from typing import Literal

RewardModeName = Literal["prefix_match", "first_token", "dense", "conditional_dense"]
_VALID_MODES: frozenset[str] = frozenset(
    {"prefix_match", "first_token", "dense", "conditional_dense"}
)


def _gt_byte_boundaries(gt_byte_parts: list[bytes]) -> set[int]:
    """Build cumulative token byte-boundary lengths ``L_gt`` for non-empty prefixes."""
    boundaries: set[int] = set()
    total = 0
    for part in gt_byte_parts:
        total += len(part)
        if total > 0:
            boundaries.add(total)
    return boundaries


def _common_prefix_len(left: bytes, right: bytes) -> int:
    """Return length of the longest common byte prefix between two byte strings."""
    limit = min(len(left), len(right))
    idx = 0
    while idx < limit and left[idx] == right[idx]:
        idx += 1
    return idx


class PrefixMatchReward:
    """Scores RPT next-token predictions against ground-truth token sequences.

    Modes:
        - ``prefix_match`` (Eq. 3): 1.0 iff predicted bytes are non-empty, form a
          prefix of ``b"".join(gt_token_bytes)``, and ``len(pred_bytes)`` lies in the
          cumulative token byte-boundary set ``L_gt``; else 0.0.
        - ``first_token``: 1.0 iff ``gt_tokens`` is non-empty and predicted bytes
          exactly equal the first ground-truth token bytes; else 0.0.
        - ``dense``: longest common byte-prefix length divided by total ground-truth
          byte length (0.0 if empty).
        - ``conditional_dense``: ``len(pred_bytes) / len(gt_concat)`` when
          ``prefix_match`` holds; else 0.0.
    """

    def __init__(self, mode: RewardModeName = "prefix_match") -> None:
        """Initialize the reward scorer with the selected mode."""
        if mode not in _VALID_MODES:
            raise ValueError(
                f"Unknown reward mode {mode!r}. Expected one of {sorted(_VALID_MODES)}."
            )
        self.mode = mode

    def score(
        self,
        prediction: str | None,
        gt_tokens: list[str] | tuple[str, ...],
    ) -> float:
        """Score a single predicted string against the ground-truth continuation tokens."""
        if prediction is None or not gt_tokens:
            return 0.0
        pred_bytes = prediction.encode("utf-8")
        if not pred_bytes:
            return 0.0
        gt_byte_parts = [tok.encode("utf-8") for tok in gt_tokens]
        gt_concat = b"".join(gt_byte_parts)
        if not gt_concat:
            return 0.0
        if self.mode == "first_token":
            return 1.0 if pred_bytes == gt_byte_parts[0] else 0.0
        if self.mode == "dense":
            return _common_prefix_len(pred_bytes, gt_concat) / float(len(gt_concat))
        boundaries = _gt_byte_boundaries(gt_byte_parts)
        is_exact_prefix = gt_concat.startswith(pred_bytes) and len(pred_bytes) in boundaries
        if not is_exact_prefix:
            return 0.0
        if self.mode == "conditional_dense":
            return len(pred_bytes) / float(len(gt_concat))
        return 1.0

    def score_group(
        self,
        predictions: list[str | None],
        gt_tokens: list[str] | tuple[str, ...],
    ) -> list[float]:
        """Score a rollout group of predictions against the same ground-truth tokens."""
        return [self.score(pred, gt_tokens) for pred in predictions]
