"""OLMo-2-style repeated n-gram filter to drop spike-inducing degenerate documents."""

from __future__ import annotations

import re
from collections import Counter

_WORD_RE = re.compile(r"\S+")


class RepeatedNgramFilter:
    """Rejects documents containing >= ``max_repeats`` occurrences of any ``1..max_n`` span."""

    def __init__(self, max_repeats: int = 32, min_n: int = 1, max_n: int = 13) -> None:
        """Validate n-gram span range and repetition threshold."""
        if max_repeats < 2:
            raise ValueError(f"max_repeats must be >= 2, got {max_repeats}.")
        if min_n < 1 or max_n < min_n:
            raise ValueError(f"Expected 1 <= min_n <= max_n, got min_n={min_n}, max_n={max_n}.")
        self.max_repeats = max_repeats
        self.min_n = min_n
        self.max_n = max_n

    def is_clean(self, text: str) -> bool:
        """Return True iff no ``n``-gram (``min_n..max_n``) repeats ``>= max_repeats`` times."""
        tokens = _WORD_RE.findall(text)
        num_tokens = len(tokens)
        if num_tokens < self.max_repeats:
            return True
        for n in range(self.max_n, self.min_n - 1, -1):
            if num_tokens < n * self.max_repeats:
                continue
            counts: Counter[tuple[str, ...]] = Counter()
            for idx in range(num_tokens - n + 1):
                gram = tuple(tokens[idx : idx + n])
                new_count = counts[gram] + 1
                if new_count >= self.max_repeats:
                    return False
                counts[gram] = new_count
        return True

    def __call__(self, text: str) -> bool:
        """Callable alias for :meth:`is_clean`."""
        return self.is_clean(text)
