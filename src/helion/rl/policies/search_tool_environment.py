"""Deterministic local TF-IDF/keyword search environment for Search-R1 rollouts."""

import math
import re
from collections import Counter
from typing import Any

from helion.rl.config.agentic_rl_config import AgenticRlConfig
from helion.rl.policies.agent_environment import AgentEnvironment
from helion.rl.rewards.exact_match_reward import ExactMatchReward

_WORD_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenization for deterministic TF-IDF scoring."""
    return _WORD_RE.findall(text.lower())


def _extract_tag(text: str, start_tag: str, end_tag: str) -> str | None:
    """Extract content between the first matching ``start_tag`` and ``end_tag``."""
    start = text.find(start_tag)
    if start == -1:
        return None
    content_start = start + len(start_tag)
    end = text.find(end_tag, content_start)
    if end == -1:
        return None
    return text[content_start:end].strip()


class SearchToolEnvironment(AgentEnvironment):
    """Local offline corpus search tool returning ``<tool_response>`` observations."""

    def __init__(
        self,
        corpus: list[dict[str, str]],
        config: AgenticRlConfig | None = None,
        top_k: int = 2,
    ) -> None:
        """Index the local ``corpus`` documents and bind delimiter tags from ``config``."""
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}.")
        self.corpus = list(corpus)
        self.config = config if config is not None else AgenticRlConfig()
        self.top_k = top_k
        self._reward = ExactMatchReward()
        self._idf, self._doc_tfs = self._build_index(self.corpus)
        self._task: dict[str, Any] = {}
        self._turns = 0
        self._submitted_answer: str | None = None
        self._done = False

    def _build_index(
        self, corpus: list[dict[str, str]]
    ) -> tuple[dict[str, float], list[Counter[str]]]:
        """Compute deterministic inverse document frequencies and per-doc term counts."""
        doc_tfs: list[Counter[str]] = []
        df: Counter[str] = Counter()
        for doc in corpus:
            text = f"{doc.get('title', '')} {doc.get('text', '')}"
            counts = Counter(_tokenize(text))
            doc_tfs.append(counts)
            df.update(counts.keys())
        num_docs = max(len(corpus), 1)
        idf = {tok: math.log((1.0 + num_docs) / (1.0 + freq)) + 1.0 for tok, freq in df.items()}
        return idf, doc_tfs

    def _retrieve(self, query: str) -> list[dict[str, str]]:
        """Rank corpus documents by TF-IDF dot product with deterministic tie-breaking."""
        q_counts = Counter(_tokenize(query))
        if not q_counts or not self.corpus:
            return []
        scored: list[tuple[float, int]] = []
        for idx, d_counts in enumerate(self._doc_tfs):
            score = sum(
                q_freq * d_counts.get(tok, 0) * (self._idf.get(tok, 0.0) ** 2)
                for tok, q_freq in q_counts.items()
            )
            if score > 0.0:
                scored.append((score, idx))
        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        return [self.corpus[idx] for _, idx in scored[: self.top_k]]

    def _wrap_response(self, body: str) -> str:
        """Wrap observation text in configured ``<tool_response>...</tool_response>`` tags."""
        return f"{self.config.tool_response_start}\n{body}\n{self.config.tool_response_end}"

    def reset(self, task: dict[str, Any]) -> str:
        """Reset turn counter, answer state, and active task; return ``task['prompt']``."""
        self._task = dict(task)
        self._turns = 0
        self._submitted_answer = None
        self._done = False
        return str(self._task.get("prompt", ""))

    def step(self, action: str) -> tuple[str, bool, dict[str, Any]]:
        """Parse ``<tool_call>`` or ``<answer>`` tags and return ``(observation, done, info)``."""
        if self._done:
            return "", True, {
                "turn": self._turns,
                "tool_called": False,
                "answered": self._submitted_answer is not None,
            }
        self._turns += 1
        answer = _extract_tag(action, self.config.answer_start, self.config.answer_end)
        if answer is not None:
            self._submitted_answer = answer
            self._done = True
            return "", True, {"turn": self._turns, "tool_called": False, "answered": True}

        query = _extract_tag(action, self.config.tool_call_start, self.config.tool_call_end)
        hit_limit = self._turns >= self.config.max_turns
        if query is None:
            msg = (
                f"No valid {self.config.tool_call_start} or "
                f"{self.config.answer_start} tag found."
            )
            obs = self._wrap_response(msg)
            self._done = hit_limit
            return obs, self._done, {"turn": self._turns, "tool_called": False, "answered": False}

        docs = self._retrieve(query)
        body = (
            "\n".join(f"[{d.get('title', 'doc')}] {d.get('text', '')}" for d in docs)
            if docs
            else "No matching documents found."
        )
        self._done = hit_limit
        info = {"turn": self._turns, "tool_called": True, "query": query, "answered": False}
        return self._wrap_response(body), self._done, info

    def verify(self) -> float:
        """Score the submitted final answer against ``task['answer']`` (``1.0`` or ``0.0``)."""
        if self._submitted_answer is None:
            return 0.0
        target = str(self._task.get("answer", ""))
        pred_norm = self._reward.normalize(self._submitted_answer).lower()
        ref_norm = self._reward.normalize(target).lower()
        return 1.0 if pred_norm == ref_norm else 0.0
