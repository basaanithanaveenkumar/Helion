"""Unit tests for Helion's frozen Stage 1 and Stage 2 pre-tokenizer regex rules."""

from helion.data.tokenization.pretokenizer_rules import (
    STAGE1_PATTERN,
    STAGE2_PATTERN,
    build_pretokenizer,
)


def test_stage1_splits_every_single_digit() -> None:
    """Spec §5 (M1 Pretokenizer): Stage 1 splits multi-digit numbers into 1-digit pieces."""
    pretok = build_pretokenizer(super_bpe_stage2=False)
    pieces = [piece for piece, _ in pretok.pre_tokenize_str("12345")]
    assert pieces == ["1", "2", "3", "4", "5"]

    mixed = [piece for piece, _ in pretok.pre_tokenize_str("v42.7x")]
    assert "4" in mixed
    assert "2" in mixed
    assert "7" in mixed
    assert all(not (len(p) > 1 and any(ch.isdigit() for ch in p)) for p in mixed)


def test_stage1_preserves_multi_space_indentation() -> None:
    """Spec §5 (M1 Pretokenizer): Stage 1 keeps 2+ space indentation runs intact."""
    pretok = build_pretokenizer(super_bpe_stage2=False)
    code = "def add(x):\n    return x + 1\n        pass"
    pieces = [piece for piece, _ in pretok.pre_tokenize_str(code)]

    # Tekken \s+(?!\S) keeps leading spaces before the final space attached to the next token.
    assert "Ġ" * 3 in pieces
    assert "Ġreturn" in pieces
    assert "Ġ" * 7 in pieces
    assert "Ġpass" in pieces


def test_stage1_attaches_single_leading_space_to_words_and_isolates_newlines() -> None:
    """Spec §5 (M1 Pretokenizer): single spaces join following word while newlines stay separate."""
    pretok = build_pretokenizer(super_bpe_stage2=False)
    pieces = [piece for piece, _ in pretok.pre_tokenize_str("hello world\nnext")]
    assert pieces[0] == "hello"
    assert pieces[1] == "Ġworld"
    assert pieces[-1] == "next"
    assert len(pieces) == 4


def test_stage2_allows_cross_whitespace_chunks_while_splitting_digits_and_newlines() -> None:
    """Spec §5 (M1 SuperBPE Stage 2): drops whitespace boundary split but keeps digit/newline."""
    stage1 = build_pretokenizer(super_bpe_stage2=False)
    stage2 = build_pretokenizer(super_bpe_stage2=True)

    s1_words = [piece for piece, _ in stage1.pre_tokenize_str("in the morning")]
    s2_words = [piece for piece, _ in stage2.pre_tokenize_str("in the morning")]
    assert len(s1_words) == 3
    assert len(s2_words) == 1
    assert s2_words[0] == "inĠtheĠmorning"

    s2_digits_nl = [piece for piece, _ in stage2.pre_tokenize_str("abc98\ndef")]
    assert s2_digits_nl == ["abc", "9", "8", "Ċ", "def"]


def test_frozen_regex_pattern_constants() -> None:
    """Spec §5 (M1 Pretokenizer): frozen pattern constants retain digit and newline rules."""
    assert r"\p{N}" in STAGE1_PATTERN
    assert r"\s+(?!\S)" in STAGE1_PATTERN
    assert r"\p{N}" in STAGE2_PATTERN
    assert r"\r?\n" in STAGE2_PATTERN
