"""Unit tests for Helion's MergeContinuation and SuperBpeTrainer."""

from pathlib import Path

import pytest

from helion.core.registry import TOKENIZERS
from helion.data.tokenization.helion_tokenizer import HelionTokenizer
from helion.data.tokenization.merge_continuation import MergeContinuation
from helion.data.tokenization.super_bpe_trainer import SuperBpeTrainer


def test_super_bpe_registered_in_tokenizers_registry() -> None:
    """Spec §5 (SuperBpeTrainer): SuperBpeTrainer is registered under 'super_bpe'."""
    assert "super_bpe" in TOKENIZERS
    assert TOKENIZERS.get("super_bpe") is SuperBpeTrainer


def test_merge_continuation_learns_cross_space_merges_deterministically() -> None:
    """Spec §5 (MergeContinuation): deterministically extends vocab and merges across spaces."""
    init_vocab = {"i": 0, "n": 1, "Ġ": 2, "t": 3, "h": 4, "e": 5, "in": 6}
    init_merges = [("i", "n")]
    chunks = [["in", "Ġ", "t", "h", "e"] for _ in range(6)]

    cont_a = MergeContinuation(
        initial_vocab=dict(init_vocab),
        initial_merges=list(init_merges),
        target_regular_vocab_size=10,
        min_frequency=2,
    )
    vocab_a, merges_a = cont_a.run(chunks)

    cont_b = MergeContinuation(
        initial_vocab=dict(init_vocab),
        initial_merges=list(init_merges),
        target_regular_vocab_size=10,
        min_frequency=2,
    )
    vocab_b, merges_b = cont_b.run(chunks)

    assert vocab_a == vocab_b
    assert merges_a == merges_b
    assert len(vocab_a) == 10
    assert merges_a[:1] == [("i", "n")]
    assert len(merges_a) == 4
    # Cross-space superword token containing 'Ġ' is learned once Stage 2 lifts word split.
    assert any("Ġ" in tok and len(tok) > 1 for tok in vocab_a)


def test_merge_continuation_respects_min_frequency_and_byte_cap() -> None:
    """Spec §5 (MergeContinuation): stops when pair counts < min_frequency or bytes capped."""
    init_vocab = {"a": 0, "b": 1, "c": 2}
    cont = MergeContinuation(
        initial_vocab=init_vocab,
        initial_merges=[],
        target_regular_vocab_size=10,
        min_frequency=5,
        stage2_max_bytes=64,
    )
    # Only 2 occurrences (< min_frequency=5), so no merges should be added.
    vocab, merges = cont.run([["a", "b"], ["a", "b"]])
    assert vocab == init_vocab
    assert merges == []


def test_super_bpe_trainer_learns_cross_word_tokens_and_keeps_tail_specials(
    tmp_path: Path,
) -> None:
    """Spec §5 (SuperBpeTrainer): Stage 2 forms superwords and keeps specials at [V-256, V-1]."""
    corpus = ["in the morning we train models\n" * 40]
    trainer = SuperBpeTrainer(
        vocab_size=560,
        transition_vocab_size=528,
        min_frequency=2,
        seed=42,
    )
    tokenizer, manifest = trainer.train(corpus, output_dir=tmp_path)

    assert isinstance(tokenizer, HelionTokenizer)
    assert tokenizer.vocab_size == 560
    assert manifest["vocab_size"] == 560
    assert tokenizer.encode_special("<|endoftext|>") == 560 - 256
    assert tokenizer.encode_special("<|pad|>") == 560 - 255

    # Cross-whitespace superword compression: "in the morning" uses fewer than 3 word tokens.
    phrase = "in the morning"
    ids = tokenizer.encode(phrase)
    assert len(ids) <= 2
    assert tokenizer.decode(ids) == phrase

    # Digits remain split into 1-digit tokens even after Stage 2.
    digit_ids = tokenizer.encode("2026")
    assert len(digit_ids) == 4
    assert tokenizer.decode(digit_ids) == "2026"


@pytest.mark.parametrize(
    ("vocab_size", "transition_vocab_size"),
    [
        (400, None),
        (560, 560),
        (560, 600),
        (560, 256),
    ],
)
def test_super_bpe_invalid_vocab_or_transition_raises_value_error(
    vocab_size: int,
    transition_vocab_size: int | None,
) -> None:
    """Spec §5 (SuperBpeTrainer): invalid vocab_size or transition_vocab_size raises ValueError."""
    with pytest.raises(ValueError):
        SuperBpeTrainer(vocab_size=vocab_size, transition_vocab_size=transition_vocab_size)
