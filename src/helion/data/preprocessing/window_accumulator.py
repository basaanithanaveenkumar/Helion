"""Streaming buffer accumulating tokenized documents into fixed-length packed windows."""

from collections.abc import Iterator

import numpy as np


class WindowAccumulator:
    """Buffers token IDs, per-token byte estimates, and domain IDs into ``seq_len + 1`` windows."""

    def __init__(self, seq_len: int) -> None:
        """Initialize empty accumulation buffers for windows of size ``seq_len + 1``."""
        self.seq_len = seq_len
        self.window_size = seq_len + 1
        self._tokens: list[int] = []
        self._bytes: list[float] = []
        self._domains: list[int] = []

    def add(
        self,
        ids: list[int],
        domain_id: int,
        bytes_per_tok: float,
    ) -> Iterator[tuple[list[int], tuple[int, int]]]:
        """Append one tokenized document and yield every completed ``(window, (dom, bytes))``."""
        self._tokens.extend(ids)
        self._bytes.extend([bytes_per_tok] * len(ids))
        self._domains.extend([domain_id] * len(ids))
        while len(self._tokens) >= self.window_size:
            win_toks = self._tokens[: self.window_size]
            win_bytes = max(1, round(sum(self._bytes[: self.seq_len])))
            win_dom = int(np.argmax(np.bincount(self._domains[: self.seq_len])))
            del self._tokens[: self.window_size]
            del self._bytes[: self.window_size]
            del self._domains[: self.window_size]
            yield win_toks, (win_dom, win_bytes)

    def flush_padded(self, pad_id: int) -> tuple[list[int], tuple[int, int]] | None:
        """Flush a trailing partial buffer right-padded with ``pad_id`` if >= 2 tokens exist."""
        if len(self._tokens) < 2:
            return None
        pad_len = self.window_size - len(self._tokens)
        win_toks = self._tokens + [pad_id] * pad_len
        win_bytes = max(1, round(sum(self._bytes)))
        win_dom = int(np.argmax(np.bincount(self._domains)))
        self._tokens.clear()
        self._bytes.clear()
        self._domains.clear()
        return win_toks, (win_dom, win_bytes)
