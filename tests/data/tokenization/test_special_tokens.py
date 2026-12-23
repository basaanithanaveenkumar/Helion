"""Unit tests for Helion's contiguous 256-slot tail SpecialTokens registry."""

import pytest

from helion.data.tokenization.special_tokens import SpecialTokens


def test_contiguous_tail_block_ids_and_reserved_padding() -> None:
    """Spec §1 & §4 (SpecialTokens): specials occupy exact IDs [vocab_size-256, vocab_size-1]."""
    for vocab_size in (512, 1024, 65536):
        specials = SpecialTokens(vocab_size=vocab_size)
        assert specials.vocab_size == vocab_size
        assert specials.first_special_id == vocab_size - 256
        assert len(specials.all_tokens) == SpecialTokens.NUM_RESERVED_SLOTS == 256
        assert len(set(specials.all_tokens)) == 256
        assert specials.all_tokens[: len(SpecialTokens.NAMED_TOKENS)] == SpecialTokens.NAMED_TOKENS

        for offset, tok_name in enumerate(specials.all_tokens):
            expected_id = vocab_size - 256 + offset
            assert specials.id_of(tok_name) == expected_id
            assert specials.is_special(expected_id) is True


def test_is_special_boundary_conditions() -> None:
    """Spec §4 (SpecialTokens): is_special is True only inside [vocab_size-256, vocab_size-1]."""
    specials = SpecialTokens(vocab_size=2048)
    assert specials.is_special(-1) is False
    assert specials.is_special(0) is False
    assert specials.is_special(2048 - 257) is False
    assert specials.is_special(2048 - 256) is True
    assert specials.is_special(2047) is True
    assert specials.is_special(2048) is False


def test_pad_differs_from_eos_and_no_unk_or_bos_exists() -> None:
    """Spec §4 & §5 (SpecialTokens): pad_id != eos_id, no <|unk|>, and no BOS token."""
    specials = SpecialTokens(vocab_size=4096)
    assert specials.eos_id == specials.id_of("<|endoftext|>")
    assert specials.pad_id == specials.id_of("<|pad|>")
    assert specials.pad_id != specials.eos_id
    assert specials.is_special(specials.eos_id) is True
    assert specials.is_special(specials.pad_id) is True

    forbidden = {"<|unk|>", "<unk>", "[UNK]", "<|bos|>", "<s>", "<|begin_of_text|>"}
    assert forbidden.isdisjoint(set(specials.all_tokens))
    for bad_tok in forbidden:
        with pytest.raises(KeyError):
            specials.id_of(bad_tok)


def test_named_chat_reasoning_fim_and_multimodal_tokens_present() -> None:
    """Spec §5 (SpecialTokens): required chat, reasoning, tool, FIM, and modality slots exist."""
    specials = SpecialTokens(vocab_size=1024)
    required = (
        "<|endoftext|>",
        "<|pad|>",
        "<|fim_prefix|>",
        "<|fim_middle|>",
        "<|fim_suffix|>",
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<tool_response>",
        "</tool_response>",
        "<|image|>",
        "<|audio|>",
    )
    ids = [specials.id_of(name) for name in required]
    assert len(set(ids)) == len(required)
    assert all(1024 - 256 <= tid < 1024 for tid in ids)


@pytest.mark.parametrize("bad_vocab_size", [-10, 0, 255, 256, 511])
def test_vocab_size_below_512_raises_value_error(bad_vocab_size: int) -> None:
    """Spec §5 (SpecialTokens): vocab_size < 512 cannot hold 256 bytes + 256 specials."""
    with pytest.raises(ValueError):
        SpecialTokens(vocab_size=bad_vocab_size)


def test_unknown_token_lookup_raises_key_error() -> None:
    """Spec §5 (SpecialTokens): id_of raises KeyError on unregistered token strings."""
    specials = SpecialTokens(vocab_size=1024)
    with pytest.raises(KeyError):
        specials.id_of("<|nonexistent_special|>")
