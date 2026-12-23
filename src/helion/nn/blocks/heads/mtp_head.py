"""Meta/Gloeckle-style parallel Multi-Token Prediction (MTP) head."""

import torch.nn as nn
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import BLOCKS
from helion.nn.layers.normalization.rms_norm import RMSNorm


@BLOCKS.register("mtp_head")
class MtpHead(nn.Module):
    """Parallel independent projection trunks predicting future offsets ``1..num_offsets``."""

    input_ports = (PortSpec("hidden_states", ("B", "T", "D"), "floating"),)
    output_ports = (PortSpec("mtp_logits", ("B", "T", "V"), "floating"),)

    num_offsets: int

    def __init__(
        self,
        model_dim: int,
        vocab_size: int,
        num_offsets: int = 4,
        use_norm: bool = True,
    ) -> None:
        """Validate ``num_offsets >= 1`` and build optional shared RMSNorm + parallel heads."""
        super().__init__()
        if model_dim <= 0:
            raise ValueError(f"model_dim must be positive, got {model_dim}.")
        if vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {vocab_size}.")
        if num_offsets < 1:
            raise ValueError(f"num_offsets must be >= 1, got {num_offsets}.")
        self.model_dim = model_dim
        self.vocab_size = vocab_size
        self.num_offsets = num_offsets
        self.shared_norm: RMSNorm | None = RMSNorm(model_dim) if use_norm else None
        self.trunks = nn.ModuleList(
            [nn.Linear(model_dim, model_dim, bias=False) for _ in range(num_offsets)]
        )
        self.unembeds = nn.ModuleList(
            [nn.Linear(model_dim, vocab_size, bias=False) for _ in range(num_offsets)]
        )

    def forward(self, hidden_states: Tensor) -> dict[int, Tensor]:
        """Return ``{offset: logits (B, T, vocab_size)}`` for offsets ``1..num_offsets``."""
        # Step 1: apply shared RMSNorm unless already normalized by upstream OutputNorm.
        normed = (
            self.shared_norm(hidden_states) if self.shared_norm is not None else hidden_states
        )  # (B, T, D)
        # Step 2: compute independent parallel logits for each future offset 1..n.
        outputs: dict[int, Tensor] = {}
        for idx, (trunk, unembed) in enumerate(zip(self.trunks, self.unembeds, strict=True)):
            proj = trunk(normed)  # (B, T, model_dim) linear trunk
            outputs[idx + 1] = unembed(proj)  # (B, T, vocab_size) unembed
        return outputs
