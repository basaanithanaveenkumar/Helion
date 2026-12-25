"""Frozen pre-tokenizer regex rules for Helion byte-level BPE and SuperBPE."""

from tokenizers import Regex, pre_tokenizers

# Mistral Tekken pattern (o200k without English contractions, single-digit \p{N}, case splitting,
# combining marks \p{M}, punctuation with trailing newlines/slashes, and whitespace rules).
TEKKEN_PATTERN: str = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
STAGE1_PATTERN: str = TEKKEN_PATTERN

# Stage 2 (SuperBPE): drops whitespace boundary splitting while keeping digit and newline splits.
STAGE2_PATTERN: str = r"\p{N}|\r?\n"


def build_pretokenizer(super_bpe_stage2: bool = False) -> pre_tokenizers.PreTokenizer:
    """Build the frozen Sequence[Split, ByteLevel] pre-tokenizer."""
    pattern = STAGE2_PATTERN if super_bpe_stage2 else STAGE1_PATTERN
    return pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(pattern), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
