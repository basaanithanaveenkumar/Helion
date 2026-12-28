"""Intra-document causal attention mask builder for EOS-packed sequences."""

import torch
from torch import Tensor


class DocumentMask:
    """Builds ``doc_id`` tensors and block-diagonal causal masks from ``eos_id`` boundaries."""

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
    def build_causal_mask(input_ids: Tensor, eos_id: int) -> Tensor:
        """Return boolean allow-mask ``(B, 1, T, T)`` where ``True`` permits attention.

        Token ``i`` may attend to token ``j`` iff ``j <= i`` and ``doc_id[i] == doc_id[j]``.
        """
        batch_size, seq_len = input_ids.shape
        doc_ids = DocumentMask.doc_ids_from_eos(input_ids, eos_id)  # (B, T)
        pos = torch.arange(seq_len, device=input_ids.device)  # (T,)
        causal = pos[:, None] >= pos[None, :]  # (T, T)
        same_doc = doc_ids[:, :, None] == doc_ids[:, None, :]  # (B, T, T)
        mask = same_doc & causal[None, :, :]  # (B, T, T)
        return mask.unsqueeze(1).expand(batch_size, 1, seq_len, seq_len)  # (B, 1, T, T)
