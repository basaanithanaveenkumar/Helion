"""Token embedding lookup layer."""

import torch
import torch.nn as nn
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import LAYERS


@LAYERS.register("token_embedding")
class TokenEmbedding(nn.Module):
    """Maps integer token IDs ``(B, T)`` to dense vectors ``(B, T, model_dim)``."""

    input_ports = (PortSpec("input_ids", ("B", "T"), "int64"),)
    output_ports = (PortSpec("output", ("B", "T", "D"), "floating"),)

    vocab_size: int
    model_dim: int

    def __init__(self, vocab_size: int, model_dim: int) -> None:
        """Validate positive ``vocab_size`` and ``model_dim``."""
        super().__init__()
        if vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {vocab_size}.")
        if model_dim <= 0:
            raise ValueError(f"model_dim must be positive, got {model_dim}.")
        self.vocab_size = vocab_size
        self.model_dim = model_dim
        self.embedding = nn.Embedding(vocab_size, model_dim)
        # Standard LLM embedding init (std=0.02) avoids massive initial logits when tied to lm_head.
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)

    @property
    def weight(self) -> nn.Parameter:
        """Return the underlying embedding weight parameter for optional head tying."""
        param = self.embedding.weight
        assert isinstance(param, nn.Parameter)
        return param

    def forward(self, input_ids: Tensor) -> Tensor:
        """Embed ``input_ids`` of shape ``(B, T)`` into ``(B, T, model_dim)``."""
        if input_ids.ndim != 2:
            raise ValueError(f"Expected 2D input_ids (B, T), got shape {tuple(input_ids.shape)}.")
        # Step 1: look up token embeddings and match active autocast dtype if enabled.
        out = self.embedding(input_ids)  # (B, T, model_dim)
        dev = out.device.type
        if torch.amp.is_autocast_available(dev) and torch.is_autocast_enabled(dev):
            out = out.to(dtype=torch.get_autocast_dtype(dev))  # (B, T, model_dim)
        return out  # (B, T, model_dim)
