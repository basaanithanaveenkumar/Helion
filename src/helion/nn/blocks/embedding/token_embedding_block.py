"""Embedding block wrapper exposing Section 9.3 ports: token_ids -> tokens."""

import torch.nn as nn
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import BLOCKS
from helion.nn.layers.embedding.token_embedding import TokenEmbedding
from helion.nn.layers.positional.sinusoidal_encoding import SinusoidalEncoding


@BLOCKS.register("token_embedding_block")
class TokenEmbeddingBlock(nn.Module):
    """Wraps ``TokenEmbedding`` (and optional sinusoidal PE) with block-level ports."""

    input_ports = (PortSpec("token_ids", ("B", "T"), "int64"),)
    output_ports = (PortSpec("tokens", ("B", "T", "D"), "floating"),)

    def __init__(
        self,
        vocab_size: int,
        model_dim: int,
        positional_encoding: str = "rope",
        max_seq_len: int = 2048,
        rope_base: float = 10000.0,
    ) -> None:
        """Initialize token embedding and optional sinusoidal positional encoding."""
        super().__init__()
        if positional_encoding not in ("rope", "sinusoidal"):
            msg = (
                f"positional_encoding must be 'rope' or 'sinusoidal', "
                f"got {positional_encoding!r}."
            )
            raise ValueError(msg)
        self.embedding = TokenEmbedding(vocab_size, model_dim)
        self.sinusoidal_pe: SinusoidalEncoding | None = (
            SinusoidalEncoding(model_dim, max_seq_len=max_seq_len, base=rope_base)
            if positional_encoding == "sinusoidal"
            else None
        )

    def forward(self, token_ids: Tensor) -> Tensor:
        """Embed ``token_ids`` ``(B, T)`` into ``tokens`` ``(B, T, D)``."""
        # Step 1: look up token embeddings.
        tokens = self.embedding(token_ids)  # (B, T, D)
        # Step 2: add sinusoidal positional encoding only when configured.
        if self.sinusoidal_pe is not None:
            tokens = self.sinusoidal_pe(tokens)  # (B, T, D)
        return tokens  # (B, T, D)
