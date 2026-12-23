"""Unit tests for Section 9.3 TokenEmbeddingBlock registry, ports, and forward behaviour."""

import pytest
import torch

from helion.core.ports.port_spec import PortSpec
from helion.core.ports.port_validator import PortValidator
from helion.core.registry import BLOCKS
from helion.nn.blocks.embedding.token_embedding_block import TokenEmbeddingBlock
from helion.nn.layers.embedding.token_embedding import TokenEmbedding
from helion.nn.layers.positional.sinusoidal_encoding import SinusoidalEncoding


def test_token_embedding_block_registered_and_declares_section_9_3_ports() -> None:
    """Requirement: §9.3 — registered as 'token_embedding_block' with token_ids -> tokens ports."""
    assert "token_embedding_block" in BLOCKS
    assert BLOCKS.get("token_embedding_block") is TokenEmbeddingBlock
    assert TokenEmbeddingBlock.input_ports == (PortSpec("token_ids", ("B", "T"), "int64"),)
    assert TokenEmbeddingBlock.output_ports == (PortSpec("tokens", ("B", "T", "D"), "floating"),)

    built = BLOCKS.build({"type": "token_embedding_block", "vocab_size": 32, "model_dim": 16})
    assert isinstance(built, TokenEmbeddingBlock)


def test_token_embedding_block_rope_mode_matches_token_embedding() -> None:
    """Requirement: §9.3 — RoPE mode omits sinusoidal PE, matches TokenEmbedding, flows grads."""
    torch.manual_seed(101)
    block = TokenEmbeddingBlock(vocab_size=32, model_dim=16, positional_encoding="rope")
    assert block.sinusoidal_pe is None

    ref = TokenEmbedding(vocab_size=32, model_dim=16)
    ref.load_state_dict(block.embedding.state_dict())
    PortValidator.attach_hooks(block, block.input_ports, block.output_ports, "embed")

    token_ids = torch.tensor([[3, 3, 9, 15], [2, 8, 12, 31]], dtype=torch.int64)
    tokens = block(token_ids)
    assert tokens.shape == (2, 4, 16)
    assert torch.equal(tokens, ref(token_ids))
    # Without additive PE, repeated token IDs at t=0 and t=1 map to identical vectors.
    assert torch.equal(tokens[0, 0], tokens[0, 1])

    tokens.sum().backward()
    assert block.embedding.weight.grad is not None
    assert torch.isfinite(block.embedding.weight.grad).all()


def test_token_embedding_block_sinusoidal_mode_adds_sinusoidal_encoding() -> None:
    """Requirement: §9.3 — sinusoidal mode adds SinusoidalEncoding(max_seq_len, rope_base)."""
    torch.manual_seed(102)
    block = TokenEmbeddingBlock(
        vocab_size=32,
        model_dim=16,
        positional_encoding="sinusoidal",
        max_seq_len=32,
        rope_base=5000.0,
    )
    assert isinstance(block.sinusoidal_pe, SinusoidalEncoding)

    ref_emb = TokenEmbedding(vocab_size=32, model_dim=16)
    ref_emb.load_state_dict(block.embedding.state_dict())
    ref_pe = SinusoidalEncoding(model_dim=16, max_seq_len=32, base=5000.0)

    token_ids = torch.tensor([[7, 7, 7, 7], [1, 4, 10, 22]], dtype=torch.int64)
    tokens = block(token_ids)
    expected = ref_pe(ref_emb(token_ids))
    # Exact fp32 match within 1e-6 since identical table parameters and weights are used.
    torch.testing.assert_close(tokens, expected, atol=1e-6, rtol=1e-6)
    assert not torch.allclose(tokens[0, 0], tokens[0, 1])


@pytest.mark.parametrize("bad_pe", ["alibi", "learned", "", "ROPE"])
def test_token_embedding_block_invalid_positional_encoding_raises_value_error(
    bad_pe: str,
) -> None:
    """Requirement: §9.3 — unknown positional_encoding raises ValueError."""
    with pytest.raises(ValueError, match="positional_encoding"):
        TokenEmbeddingBlock(vocab_size=32, model_dim=16, positional_encoding=bad_pe)
