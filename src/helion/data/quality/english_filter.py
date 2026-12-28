"""English-only text and metadata filter for pretraining datasets."""

from __future__ import annotations

import json
import re
from typing import Any

_ENGLISH_CODES = frozenset({"en", "eng", "en-us", "en-gb", "english"})
_LATIN_LETTER_RE = re.compile(r"[A-Za-z]")


class EnglishFilter:
    """Accepts only English records using optional metadata tags and Latin script ratio."""

    def __init__(
        self,
        min_latin_letter_ratio: float = 0.65,
        max_non_ascii_ratio: float = 0.08,
    ) -> None:
        """Validate character-ratio thresholds used when filtering English text."""
        if not 0.0 <= min_latin_letter_ratio <= 1.0:
            raise ValueError(
                f"min_latin_letter_ratio must be in [0, 1], got {min_latin_letter_ratio}."
            )
        if not 0.0 <= max_non_ascii_ratio <= 1.0:
            raise ValueError(
                f"max_non_ascii_ratio must be in [0, 1], got {max_non_ascii_ratio}."
            )
        self.min_latin_letter_ratio = min_latin_letter_ratio
        self.max_non_ascii_ratio = max_non_ascii_ratio

    @staticmethod
    def _extract_metadata_languages(record: dict[str, Any]) -> set[str]:
        """Extract normalized language tags from ``language``, ``lang``, or JSON ``metadata``."""
        found: set[str] = set()
        for key in ("language", "lang"):
            val = record.get(key)
            if isinstance(val, str) and val.strip():
                found.add(val.strip().lower())
        meta = record.get("metadata")
        if isinstance(meta, str) and meta.strip().startswith(("[", "{")):
            try:
                parsed = json.loads(meta)
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, list):
                items = parsed
            elif isinstance(parsed, dict):
                items = [parsed]
            else:
                items = []
            for entry in items:
                if isinstance(entry, dict):
                    lang = entry.get("lang") or entry.get("language")
                    if isinstance(lang, str) and lang.strip():
                        found.add(lang.strip().lower())
        elif isinstance(meta, dict):
            lang = meta.get("lang") or meta.get("language")
            if isinstance(lang, str) and lang.strip():
                found.add(lang.strip().lower())
        return found

    def is_english(self, record: dict[str, Any], text: str) -> bool:
        """Return True only if metadata tags (when present) and text script look English."""
        langs = self._extract_metadata_languages(record)
        if langs and not (langs & _ENGLISH_CODES):
            return False
        if not text or not text.strip():
            return False
        total_chars = len(text)
        non_ascii = sum(1 for ch in text if ord(ch) > 127)
        if non_ascii / total_chars > self.max_non_ascii_ratio:
            return False
        letters = sum(1 for ch in text if ch.isalpha())
        if letters == 0:
            return False
        latin_letters = len(_LATIN_LETTER_RE.findall(text))
        return (latin_letters / letters) >= self.min_latin_letter_ratio

    def __call__(self, record: dict[str, Any], text: str) -> bool:
        """Callable alias for :meth:`is_english`."""
        return self.is_english(record, text)
