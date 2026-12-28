"""Unit tests for ``DocumentMask`` intra-document causal masking."""

import torch

from helion.nn.layers.attention.document_mask import DocumentMask


def test_isolates_packed_documents_and_preserves_causality() -> None:
    eos_id = 2
    tokens = torch.tensor([[10, 11, eos_id, 20, 21, 22]], dtype=torch.long)
    doc_ids = DocumentMask.doc_ids_from_eos(tokens, eos_id)
    assert doc_ids.tolist() == [[0, 0, 0, 1, 1, 1]]

    mask = DocumentMask.build_causal_mask(tokens, eos_id)
    assert mask.shape == (1, 1, 6, 6)
    # Token 3 (first token of doc 1) may attend ONLY to itself, never to doc 0.
    assert mask[0, 0, 3].tolist() == [False, False, False, True, False, False]
    # Token 5 (last token of doc 1) may attend to doc 1 tokens 3..5 only.
    assert mask[0, 0, 5].tolist() == [False, False, False, True, True, True]
    # Perturbing doc 0 does not alter doc 1 mask entries.
    assert not mask[0, 0, 3:, :3].any()

    # Position IDs reset to 0 right after EOS.
    pos_ids = DocumentMask.position_ids_from_eos(tokens, eos_id)
    assert pos_ids.tolist() == [[0, 1, 2, 0, 1, 2]]

    # Sliding-window variant restricts attention to both same_doc AND distance < window_size.
    swa_mask = DocumentMask.build_causal_mask(tokens, eos_id, window_size=2)
    assert swa_mask[0, 0, 5].tolist() == [False, False, False, False, True, True]
