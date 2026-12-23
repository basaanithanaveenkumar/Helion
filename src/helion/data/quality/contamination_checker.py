"""13-gram benchmark contamination checker against local evaluation files."""

import json
import re
from collections.abc import Iterable
from pathlib import Path

_WORD_RE = re.compile(r"\w+")


class ContaminationChecker:
    """Detects 13-gram overlap between training documents and held-out benchmark texts."""

    def __init__(self, eval_texts: Iterable[str], ngram_size: int = 13) -> None:
        """Index normalized n-grams from ``eval_texts``."""
        if ngram_size < 1:
            raise ValueError(f"ngram_size must be >= 1, got {ngram_size}.")
        self.ngram_size = ngram_size
        self._eval_ngrams: set[tuple[str, ...]] = set()
        for text in eval_texts:
            self._eval_ngrams.update(self._extract_ngrams(text))
        self._total = 0
        self._contaminated = 0

    def _extract_ngrams(self, text: str) -> list[tuple[str, ...]]:
        """Extract normalized word n-grams from ``text``."""
        words = _WORD_RE.findall(text.lower())
        if len(words) < self.ngram_size:
            return []
        return [
            tuple(words[idx : idx + self.ngram_size])
            for idx in range(len(words) - self.ngram_size + 1)
        ]

    @classmethod
    def from_files(
        cls,
        paths: Iterable[str | Path],
        ngram_size: int = 13,
    ) -> "ContaminationChecker":
        """Load evaluation texts from local ``.txt`` or ``.jsonl`` files."""
        texts: list[str] = []
        for raw_path in paths:
            file_path = Path(raw_path)
            if not file_path.is_file():
                raise FileNotFoundError(f"Eval file not found: {file_path}")
            is_jsonl = file_path.suffix.lower() == ".jsonl"
            with file_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    if is_jsonl:
                        record = json.loads(stripped)
                        texts.append(str(record.get("text", "")))
                    else:
                        texts.append(stripped)
        return cls(eval_texts=texts, ngram_size=ngram_size)

    def check(self, text: str) -> bool:
        """Return True iff ``text`` shares at least one n-gram with the indexed eval set."""
        self._total += 1
        found = any(gram in self._eval_ngrams for gram in self._extract_ngrams(text))
        if found:
            self._contaminated += 1
        return found

    def summary(self) -> dict[str, float]:
        """Return ``{"total", "contaminated", "contamination_rate"}``."""
        return {
            "total": float(self._total),
            "contaminated": float(self._contaminated),
            "contamination_rate": self._contaminated / max(1, self._total),
        }
