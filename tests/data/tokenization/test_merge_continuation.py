"""Unit tests for SuperBPE Stage 2 MergeContinuation."""

import pytest

from helion.data.tokenization.merge_continuation import MergeContinuation


def test_merge_continuation_learns_cross_whitespace_merges_up_to_vocab_size() -> None:
    """Stage 2 merges across whitespace boundaries and stops at target_regular_vocab_size."""
    initial_vocab = {"of": 0, "Ġthe": 1, "Ġworld": 2, "in": 3}
    initial_merges = [("Ġ", "t")]
    chunks = [["of", "Ġthe", "Ġworld"]] * 4 + [["in", "Ġthe"]] * 2

    cont_one = MergeContinuation(
        initial_vocab=initial_vocab,
        initial_merges=initial_merges,
        target_regular_vocab_size=5,
        min_frequency=2,
    )
    vocab_one, merges_one = cont_one.run(chunks)
    assert len(vocab_one) == 5
    assert vocab_one["ofĠthe"] == 4
    assert merges_one == [("Ġ", "t"), ("of", "Ġthe")]

    cont_two = MergeContinuation(
        initial_vocab=initial_vocab,
        initial_merges=initial_merges,
        target_regular_vocab_size=6,
        min_frequency=2,
    )
    vocab_two, merges_two = cont_two.run(chunks)
    assert len(vocab_two) == 6
    assert "ofĠtheĠworld" in vocab_two
    assert len(merges_two) == 3


def test_merge_continuation_min_frequency_and_byte_budget() -> None:
    """Continuation stops when no pair reaches min_frequency and honors stage2_max_bytes."""
    base_vocab = {"a": 0, "Ġb": 1, "Ġc": 2}
    cont = MergeContinuation(
        initial_vocab=base_vocab,
        initial_merges=[],
        target_regular_vocab_size=10,
        min_frequency=3,
    )
    vocab, merges = cont.run([["a", "Ġb"], ["a", "Ġb"]])
    assert vocab == base_vocab
    assert merges == []

    capped = MergeContinuation(
        initial_vocab=base_vocab,
        initial_merges=[],
        target_regular_vocab_size=4,
        min_frequency=2,
        stage2_max_bytes=8,
    )
    cap_vocab, _ = capped.run([["a", "Ġb"], ["a", "Ġb"], ["Ġb", "Ġc"], ["Ġb", "Ġc"]])
    assert "aĠb" in cap_vocab
    assert "ĠbĠc" not in cap_vocab


def test_merge_continuation_validates_init_args() -> None:
    """MergeContinuation rejects target vocab smaller than initial vocab or non-positive caps."""
    vocab = {"a": 0, "b": 1}
    with pytest.raises(ValueError, match="target_regular_vocab_size"):
        MergeContinuation(vocab, [], target_regular_vocab_size=1)
    with pytest.raises(ValueError, match="min_frequency"):
        MergeContinuation(vocab, [], target_regular_vocab_size=4, min_frequency=0)
    with pytest.raises(ValueError, match="stage2_max_bytes"):
        MergeContinuation(vocab, [], target_regular_vocab_size=4, stage2_max_bytes=0)
