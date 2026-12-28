"""Intra-document causal attention mask and position-ID reset builder for EOS-packed sequences."""

import torch
from torch import Tensor


class DocumentMask:
    """Builds ``doc_id`` tensors, reset ``position_ids``, and block-diagonal causal masks."""

    @staticmethod
    def doc_ids_from_eos(input_ids: Tensor, eos_id: int) -> Tensor:
        """Assign monotonically increasing document IDs, incrementing right after each ``eos_id``.

        Args:
            input_ids: Token IDs of shape ``(B, T)``.
            eos_id: End-of-document separator token ID.

        Returns:
            Integer ``doc_ids`` of shape ``(B, T)``.
        """
        is_eos = input_ids == eos_id  # (B, T)
        shifted = torch.zeros_like(is_eos)  # (B, T)
        shifted[:, 1:] = is_eos[:, :-1]  # (B, T): new doc begins after EOS
        return shifted.long().cumsum(dim=-1)  # (B, T)

    @staticmethod
    def position_ids_from_eos(input_ids: Tensor, eos_id: int) -> Tensor:
        """Reset 0-based position IDs back to ``0`` at the start of every packed document."""
        batch_size, seq_len = input_ids.shape
        doc_ids = DocumentMask.doc_ids_from_eos(input_ids, eos_id)  # (B, T)
        pos_ids = torch.zeros((batch_size, seq_len), device=input_ids.device, dtype=torch.long)
        for b in range(batch_size):
            row = doc_ids[b]
            change = torch.ones(seq_len, device=input_ids.device, dtype=torch.bool)
            change[1:] = row[1:] != row[:-1]
            starts = torch.arange(seq_len, device=input_ids.device, dtype=torch.long)
            last_start = torch.where(change, starts, torch.zeros_like(starts)).cummax(dim=0).values
            pos_ids[b] = starts - last_start  # (T,)
        return pos_ids

    @staticmethod
    def build_causal_mask(
        input_ids: Tensor, eos_id: int, window_size: int | None = None
    ) -> Tensor:
        """Return boolean allow-mask ``(B, 1, T, T)`` isolating docs (and optional SWA window).

        Token ``i`` may attend to token ``j`` iff ``j <= i``, ``doc_id[i] == doc_id[j]``,
        and (when ``window_size`` is set) ``i - j < window_size``.
        """
        batch_size, seq_len = input_ids.shape
        doc_ids = DocumentMask.doc_ids_from_eos(input_ids, eos_id)  # (B, T)
        pos = torch.arange(seq_len, device=input_ids.device)  # (T,)
        dist = pos[:, None] - pos[None, :]  # (T, T)
        causal = dist >= 0  # (T, T)
        if window_size is not None:
            causal = causal & (dist < window_size)  # (T, T)
        same_doc = doc_ids[:, :, None] == doc_ids[:, None, :]  # (B, T, T)
        mask = same_doc & causal[None, :, :]  # (B, T, T)
        return mask.unsqueeze(1).expand(batch_size, 1, seq_len, seq_len)  # (B, 1, T, T)
