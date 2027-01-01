"""Preference pair batch collator with exact ``SftLossMask`` prompt masking parity."""

from typing import Any

import torch
from torch import Tensor

from helion.core.registry import PROCESSORS
from helion.data.tokenization.sft_loss_mask import SftLossMask


@PROCESSORS.register("dpo_pair_collator")
class DpoPairCollator:
    """Encodes canonical preference dicts into prompt-masked chosen/rejected tensors."""

    def __init__(
        self,
        tokenizer: Any,
        max_seq_len: int = 2048,
        ignore_index: int = -100,
    ) -> None:
        """Bind tokenizer, max sequence length, and ignored label index."""
        if max_seq_len < 2:
            raise ValueError(f"max_seq_len must be >= 2, got {max_seq_len}.")
        self.tokenizer = tokenizer
        self.max_seq_len = int(max_seq_len)
        self.ignore_index = int(ignore_index)
        self._pad_id = int(tokenizer.special_tokens.pad_id)
        self._masker = SftLossMask(tokenizer=tokenizer, strip_prior_thinking=False)

    def _encode_one(
        self, prompt_messages: list[dict[str, Any]], response: str
    ) -> tuple[list[int], list[int]]:
        """Encode ``prompt_messages + assistant(response)`` using ``SftLossMask``."""
        messages = [*prompt_messages, {"role": "assistant", "content": response}]
        encoded = self._masker.encode_conversation(messages, max_length=None)
        ids = encoded["input_ids"][: self.max_seq_len]
        lbls = [
            self.ignore_index if label == self._masker.IGNORE_INDEX else label
            for label in encoded["labels"][: self.max_seq_len]
        ]
        return ids, lbls

    def _pad_sequences(self, pairs: list[tuple[list[int], list[int]]]) -> tuple[Tensor, Tensor]:
        """Right-pad a list of ``(ids, labels)`` sequences to the batch max length."""
        max_len = max(len(ids) for ids, _ in pairs)
        batch_ids: list[list[int]] = []
        batch_labels: list[list[int]] = []
        for ids, lbls in pairs:
            pad_len = max_len - len(ids)
            batch_ids.append(ids + [self._pad_id] * pad_len)
            batch_labels.append(lbls + [self.ignore_index] * pad_len)
        return (
            torch.tensor(batch_ids, dtype=torch.long),
            torch.tensor(batch_labels, dtype=torch.long),
        )

    def collate(self, records: list[dict[str, Any]]) -> dict[str, Tensor]:
        """Convert canonical preference records into padded chosen/rejected tensor dicts."""
        if not records:
            raise ValueError("Cannot collate an empty list of preference records.")
        chosen_pairs: list[tuple[list[int], list[int]]] = []
        rejected_pairs: list[tuple[list[int], list[int]]] = []
        for idx, rec in enumerate(records):
            messages = rec.get("messages")
            chosen = rec.get("chosen")
            rejected = rec.get("rejected")
            if not isinstance(messages, list) or not messages:
                raise ValueError(f"Record {idx} missing non-empty canonical 'messages' list.")
            if not isinstance(chosen, str) or not chosen.strip():
                raise ValueError(f"Record {idx} missing non-empty 'chosen' response.")
            if not isinstance(rejected, str) or not rejected.strip():
                raise ValueError(f"Record {idx} missing non-empty 'rejected' response.")
            chosen_pairs.append(self._encode_one(messages, chosen))
            rejected_pairs.append(self._encode_one(messages, rejected))
        chosen_ids, chosen_lbls = self._pad_sequences(chosen_pairs)
        rejected_ids, rejected_lbls = self._pad_sequences(rejected_pairs)
        return {
            "chosen_input_ids": chosen_ids,
            "chosen_labels": chosen_lbls,
            "rejected_input_ids": rejected_ids,
            "rejected_labels": rejected_lbls,
        }

    def __call__(self, records: list[dict[str, Any]]) -> dict[str, Tensor]:
        """Alias for ``collate``."""
        return self.collate(records)
