"""Unit tests for Helion's byte-level BpeTrainer."""

from pathlib import Path

import pytest

from helion.core.registry import TOKENIZERS
from helion.data.tokenization.bpe_trainer import BpeTrainer
from helion.data.tokenization.helion_tokenizer import HelionTokenizer


def test_bpe_trainer_registered_in_tokenizers_registry() -> None:
    """Spec §5 (BpeTrainer): BpeTrainer is registered in TOKENIZERS under 'bpe'."""
    assert "bpe" in TOKENIZERS
    assert TOKENIZERS.get("bpe") is BpeTrainer


def test_train_places_specials_in_tail_even_with_unfilled_regular_slots() -> None:
    """Spec §4 & §5 (BpeTrainer): unfilled slots are padded so specials sit at [V-256, V-1]."""
    trainer = BpeTrainer(vocab_size=640, min_frequency=2, seed=7)
    # Tiny corpus can only learn 1 merge ('a'+'b'), leaving unfilled regular slots below 384.
    tokenizer, manifest = trainer.train(["ab ab"])

    assert isinstance(tokenizer, HelionTokenizer)
    assert tokenizer.vocab_size == 640
    assert manifest["seed"] == 7
    assert manifest["vocab_size"] == 640
    assert isinstance(manifest["unfilled_slots"], int)
    assert manifest["unfilled_slots"] > 0
    assert isinstance(manifest["data_hash"], str) and len(manifest["data_hash"]) > 0

    assert tokenizer.encode_special("<|endoftext|>") == 640 - 256
    last_special = tokenizer.special_tokens.all_tokens[-1]
    assert tokenizer.encode_special(last_special) == 639


def test_train_learns_merges_and_round_trips_utf8_and_code() -> None:
    """Spec §5 (BpeTrainer): trained BPE compresses repeated text and decodes UTF-8 losslessly."""
    corpus = [
        "def compute_loss(logits, targets):\n    return (logits - targets) ** 2\n" * 12,
        "Helion pretraining stack with UTF-8 café, naïve, 日本語, 🚀, and 2026!\n" * 8,
    ]
    trainer = BpeTrainer(vocab_size=576, min_frequency=2, seed=42)
    tokenizer, manifest = trainer.train(corpus)

    assert manifest["unfilled_slots"] == 0
    probe = "def compute_loss(x):\n    return x + 2026 # 🚀 日本語"
    encoded = tokenizer.encode(probe)
    assert len(encoded) < len(probe.encode("utf-8"))
    assert all(0 <= tid < 576 - 256 for tid in encoded)
    assert tokenizer.decode(encoded) == probe


def test_train_determinism_and_save_reload(tmp_path: Path) -> None:
    """Spec §5 (BpeTrainer): fixed seed yields deterministic encoding, hash, and saved JSON."""
    corpus = ["alpha beta gamma delta\n" * 15, "    indented_block = 1234\n" * 15]
    out_a = tmp_path / "tok_a"
    out_b = tmp_path / "tok_b"

    tok_a, man_a = BpeTrainer(vocab_size=544, min_frequency=2, seed=99).train(corpus, out_a)
    tok_b, man_b = BpeTrainer(vocab_size=544, min_frequency=2, seed=99).train(corpus, out_b)

    assert man_a["data_hash"] == man_b["data_hash"]
    assert man_a["unfilled_slots"] == man_b["unfilled_slots"]
    sample = "alpha beta\n    indented_block = 987"
    assert tok_a.encode(sample) == tok_b.encode(sample)

    json_candidates = list(out_a.glob("*.json"))
    assert len(json_candidates) >= 1
    default_json = out_a / "tokenizer.json"
    tok_file = default_json if default_json.exists() else json_candidates[0]
    reloaded = HelionTokenizer.load(tok_file)
    assert reloaded.vocab_size == 544
    assert reloaded.encode(sample) == tok_a.encode(sample)


@pytest.mark.parametrize(
    ("vocab_size", "min_frequency"),
    [
        (256, 2),
        (511, 2),
        (0, 2),
        (512, 0),
        (512, -1),
    ],
)
def test_invalid_hyperparameters_raise_value_error(vocab_size: int, min_frequency: int) -> None:
    """Spec §5 (BpeTrainer): vocab_size < 512 or min_frequency < 1 raises ValueError."""
    with pytest.raises(ValueError):
        BpeTrainer(vocab_size=vocab_size, min_frequency=min_frequency)
