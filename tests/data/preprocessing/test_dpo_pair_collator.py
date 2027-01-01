"""Unit tests for Helion's DpoPairCollator with offline SpecialTokens tokenizer."""

import pytest
import torch

from helion.core.registry import PROCESSORS
from helion.data.preprocessing.dpo_pair_collator import DpoPairCollator
from helion.data.tokenization.sft_loss_mask import SftLossMask
from helion.data.tokenization.special_tokens import SpecialTokens


class _FakeTokenizer:
    """Deterministic byte-level offline tokenizer backed by SpecialTokens."""

    def __init__(self, vocab_size: int = 65536) -> None:
        self.special_tokens = SpecialTokens(vocab_size=vocab_size)
        self._byte_offset = 100

    def encode_special(self, token: str) -> int:
        """Return exact special token ID from SpecialTokens."""
        return self.special_tokens.id_of(token)

    def encode(
        self, text: str, allow_special: bool = False, add_special_tokens: bool = False
    ) -> list[int]:
        """Encode UTF-8 bytes into deterministic non-special token IDs."""
        _ = (allow_special, add_special_tokens)
        return [self._byte_offset + b for b in text.encode("utf-8")]


def test_dpo_pair_collator_registered() -> None:
    """DpoPairCollator is registered under PROCESSORS['dpo_pair_collator']."""
    assert PROCESSORS.get("dpo_pair_collator") is DpoPairCollator


def test_dpo_pair_collator_padding_dtypes_and_sft_mask_parity() -> None:
    """Collated tensors are torch.long, right-padded, and match SftLossMask exactly."""
    tok = _FakeTokenizer()
    collator = DpoPairCollator(tokenizer=tok, max_seq_len=256)
    masker = SftLossMask(tokenizer=tok, strip_prior_thinking=False)

    records = [
        {
            "messages": [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "2+2?"},
                {"role": "tool", "content": "4"},
            ],
            "chosen": "4",
            "rejected": "five hundred",
        },
        {
            "messages": [{"role": "user", "content": "Hi"}],
            "chosen": "Hello there!",
            "rejected": "No",
        },
    ]

    batch = collator(records)
    assert set(batch.keys()) == {
        "chosen_input_ids",
        "chosen_labels",
        "rejected_input_ids",
        "rejected_labels",
    }
    for tensor in batch.values():
        assert tensor.dtype == torch.long
        assert tensor.shape[0] == 2

    pad_id = tok.special_tokens.pad_id
    im_end_id = tok.encode_special("<|im_end|>")
    im_start_id = tok.encode_special("<|im_start|>")

    # Verify exact SftLossMask parity and right-padding on record 0 (chosen)
    ref0 = masker.encode_conversation(
        [*records[0]["messages"], {"role": "assistant", "content": records[0]["chosen"]}]
    )
    seq_len_0 = len(ref0["input_ids"])
    assert batch["chosen_input_ids"][0, :seq_len_0].tolist() == ref0["input_ids"]
    assert batch["chosen_labels"][0, :seq_len_0].tolist() == ref0["labels"]

    # System, user, tool, and assistant header <|im_start|> must all be -100
    im_start_positions = [i for i, tid in enumerate(ref0["input_ids"]) if tid == im_start_id]
    assert len(im_start_positions) == 4
    assert all(ref0["labels"][i] == -100 for i in im_start_positions)

    # Closing assistant <|im_end|> and assistant reply tokens are unmasked
    unmasked = [tid for tid in ref0["labels"] if tid != -100]
    assert unmasked[-1] == im_end_id
    assert unmasked[:-1] == tok.encode("4")

    # Right padding on the shorter sequence uses pad_id / -100
    max_chosen = batch["chosen_input_ids"].shape[1]
    if seq_len_0 < max_chosen:
        assert torch.all(batch["chosen_input_ids"][0, seq_len_0:] == pad_id)
        assert torch.all(batch["chosen_labels"][0, seq_len_0:] == -100)


def test_dpo_pair_collator_truncation_and_validation() -> None:
    """max_seq_len truncates long sequences; invalid inputs raise ValueError."""
    tok = _FakeTokenizer()
    with pytest.raises(ValueError, match="max_seq_len"):
        DpoPairCollator(tokenizer=tok, max_seq_len=1)

    collator = DpoPairCollator(tokenizer=tok, max_seq_len=12)
    batch = collator.collate(
        [
            {
                "messages": [{"role": "user", "content": "A" * 50}],
                "chosen": "B" * 50,
                "rejected": "C" * 50,
            }
        ]
    )
    assert batch["chosen_input_ids"].shape == (1, 12)
    assert batch["chosen_labels"].shape == (1, 12)
    assert batch["rejected_input_ids"].shape == (1, 12)
    assert batch["rejected_labels"].shape == (1, 12)

    with pytest.raises(ValueError, match="empty"):
        collator.collate([])
    with pytest.raises(ValueError, match="messages"):
        collator.collate([{"messages": [], "chosen": "ok", "rejected": "bad"}])
    with pytest.raises(ValueError, match="chosen"):
        collator.collate(
            [{"messages": [{"role": "user", "content": "x"}], "chosen": "  ", "rejected": "no"}]
        )
    with pytest.raises(ValueError, match="rejected"):
        collator.collate(
            [{"messages": [{"role": "user", "content": "x"}], "chosen": "ok", "rejected": ""}]
        )
