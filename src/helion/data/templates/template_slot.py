"""Immutable slot formatter that renders and safely tokenizes template segments."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from helion.core.errors.config_schema_error import ConfigSchemaError

if TYPE_CHECKING:
    from helion.data.tokenization.helion_tokenizer import HelionTokenizer

CONTENT_PLACEHOLDER = "{{content}}"


@dataclass(frozen=True)
class TemplateSlot:
    """Ordered sequence of literal text, special tokens, and optional ``{{content}}``."""

    parts: tuple[str, ...]
    special_tokens: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        """Validate all slot parts are strings."""
        if not all(isinstance(part, str) for part in self.parts):
            raise ConfigSchemaError("TemplateSlot parts must all be strings.")

    def render(self, content: str = "") -> str:
        """Render slot parts to text, substituting ``{{content}}`` where present."""
        rendered: list[str] = []
        for part in self.parts:
            rendered.append(content if part == CONTENT_PLACEHOLDER else part)
        return "".join(rendered)

    def encode(
        self,
        tokenizer: "HelionTokenizer",
        content: str = "",
        available_specials: frozenset[str] | None = None,
    ) -> list[int]:
        """Encode declared special tokens via ``encode_special`` and text safely."""
        known = (
            available_specials
            if available_specials is not None
            else frozenset(tokenizer.special_tokens.all_tokens)
        )
        token_ids: list[int] = []
        for part in self.parts:
            if not part:
                continue
            if part == CONTENT_PLACEHOLDER:
                if content:
                    token_ids.extend(tokenizer.encode(content, allow_special=False))
                continue
            if part in self.special_tokens and part in known:
                token_ids.append(tokenizer.encode_special(part))
            else:
                token_ids.extend(tokenizer.encode(part, allow_special=False))
        return token_ids

    def encode_with_stop_mask(
        self,
        tokenizer: "HelionTokenizer",
        stop_words: frozenset[str],
        ignore_index: int = -100,
    ) -> tuple[list[int], list[int]]:
        """Encode a tail slot keeping declared stop tokens in loss and masking delimiters."""
        known = frozenset(tokenizer.special_tokens.all_tokens)
        ids: list[int] = []
        labels: list[int] = []
        for part in self.parts:
            if not part:
                continue
            if part in self.special_tokens and part in known:
                tid = tokenizer.encode_special(part)
                ids.append(tid)
                labels.append(tid if part in stop_words else ignore_index)
            else:
                part_ids = tokenizer.encode(part, allow_special=False)
                ids.extend(part_ids)
                labels.extend([ignore_index] * len(part_ids))
        return ids, labels
