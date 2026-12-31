"""Deterministic binary ORM validator for reasoning tags and final-answer formatting."""

import json
import re
from typing import Literal

from helion.rl.rewards.math_symbolic_reward import MathSymbolicReward

AnswerFormat = Literal["boxed", "answer_tag", "tool_call_json"]
_ANSWER_TAG_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)


class FormatValidatorReward:
    """Checks ``<think>...</think>`` ordering and required final-answer format."""

    def __init__(
        self,
        answer_format: AnswerFormat = "boxed",
        require_non_empty_think: bool = True,
    ) -> None:
        """Configure target final-answer format and non-empty reasoning requirement."""
        if answer_format not in ("boxed", "answer_tag", "tool_call_json"):
            raise ValueError(f"Unsupported answer_format: {answer_format!r}.")
        self.answer_format = answer_format
        self.require_non_empty_think = require_non_empty_think
        self._math_extractor = MathSymbolicReward()

    def _has_valid_think_block(self, response: str) -> tuple[bool, str]:
        """Validate single ordered ``<think>...</think>`` block and return trailing text."""
        if response.count("<think>") != 1 or response.count("</think>") != 1:
            return False, ""
        start = response.find("<think>")
        end = response.find("</think>")
        if start >= end:
            return False, ""
        reasoning = response[start + len("<think>") : end].strip()
        if self.require_non_empty_think and not reasoning:
            return False, ""
        return True, response[end + len("</think>") :]

    def _has_valid_answer(self, trailing: str) -> bool:
        """Check whether text after ``</think>`` satisfies ``self.answer_format``."""
        if self.answer_format == "boxed":
            boxed = self._math_extractor.extract_boxed(trailing)
            return boxed is not None and bool(boxed.strip())
        if self.answer_format == "answer_tag":
            match = _ANSWER_TAG_RE.search(trailing)
            return match is not None and bool(match.group(1).strip())
        match = _TOOL_CALL_RE.search(trailing)
        if match is None:
            return False
        try:
            payload = json.loads(match.group(1).strip())
        except json.JSONDecodeError:
            return False
        return isinstance(payload, (dict, list))

    def score(self, response: str, reference: str | None = None) -> float:
        """Return 1.0 iff ``<think>...</think>`` and required answer format are valid."""
        del reference
        think_ok, trailing = self._has_valid_think_block(response)
        if not think_ok:
            return 0.0
        return 1.0 if self._has_valid_answer(trailing) else 0.0

    def score_batch(
        self, responses: list[str], references: list[str | None] | None = None
    ) -> list[float]:
        """Score a batch of responses against the configured format contract."""
        if references is not None and len(responses) != len(references):
            raise ValueError(
                f"Length mismatch: {len(responses)} responses vs {len(references)} references."
            )
        return [self.score(resp) for resp in responses]
