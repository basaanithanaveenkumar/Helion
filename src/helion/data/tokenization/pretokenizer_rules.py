"""Frozen pre-tokenizer regex rules for Helion byte-level BPE and SuperBPE."""

from tokenizers import Regex, pre_tokenizers

# Single-digit splitting (\p{N}), preserved multi-space and tab indentation, optional
# leading-space words, punctuation, and newlines.
STAGE1_PATTERN: str = r"\p{N}|[ ]{2,}|\t+| ?\p{L}+|\r?\n|[^\s\p{L}\p{N}]+"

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
