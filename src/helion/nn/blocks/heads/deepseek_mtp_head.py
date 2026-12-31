"""DeepSeek-V3 sequential MTP head supporting unrolled chained and looped shared-block modes."""

from typing import Any

import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import BLOCKS
from helion.nn.blocks.heads.deepseek_mtp_stage import DeepSeekMtpStage
from helion.nn.layers.positional.rotary_embedding import RotaryEmbedding


def _resolve_loop_counts(
    num_offsets: int, share_weights: bool, loop_counts: list[int] | None
) -> list[int]:
    """Validate explicit ``loop_counts`` or return mode-specific defaults."""
    if loop_counts is None:
        return [i + 2 for i in range(num_offsets)] if share_weights else [1] * num_offsets
    if len(loop_counts) != num_offsets:
        raise ValueError(
            f"loop_counts length {len(loop_counts)} must match num_offsets={num_offsets}."
        )
    for k in loop_counts:
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError(f"loop_counts entries must be int >= 1 (not bool), got {k!r}.")
    return list(loop_counts)


def _shift_embeddings(token_embeddings: Tensor, shift: int) -> Tensor:
    """Left-shift embeddings by ``shift`` steps and pad the tail with zeros to keep (B, T, D)."""
    batch_size, _, dim = token_embeddings.shape
    pad = token_embeddings.new_zeros((batch_size, shift, dim))  # (B, shift, D)
    return torch.cat([token_embeddings[:, shift:, :], pad], dim=1)  # (B, T, D)


@BLOCKS.register("deepseek_mtp_head")
class DeepSeekMtpHead(nn.Module):
    """Chains sequential MTP stages predicting future offsets ``2 .. num_offsets + 1``."""

    input_ports = (
        PortSpec("hidden_states", ("B", "T", "D"), "floating"),
        PortSpec("token_embeddings", ("B", "T", "D"), "floating"),
    )
    output_ports = (PortSpec("mtp_hidden_states", ("B", "T", "D"), "floating"),)

    model_dim: int
    num_offsets: int
    share_weights: bool
    loop_counts: list[int]
    use_gradient_checkpointing: bool
    stages: nn.ModuleList | None
    shared_stage: DeepSeekMtpStage | None
    offset_embed: nn.Embedding | None
    loop_embed: nn.Embedding | None

    def __init__(
        self, model_dim: int, num_heads: int, num_kv_heads: int, ffn_hidden_dim: int,
        num_offsets: int = 5, share_weights: bool = False,
        loop_counts: list[int] | None = None, use_qk_norm: bool = True,
        use_rope: bool = True, max_seq_len: int = 8192, rope_base: float = 10000.0,
        norm_eps: float = 1e-6, dropout: float = 0.0, use_bias: bool = False,
        flash_attention: str = "auto", use_fused_projections: bool = True,
        rope: RotaryEmbedding | None = None, use_gradient_checkpointing: bool = False,
    ) -> None:
        """Validate configuration and construct unrolled or shared-block MTP stages."""
        super().__init__()
        if min(model_dim, num_heads, num_kv_heads, ffn_hidden_dim, num_offsets) <= 0:
            raise ValueError(
                "model_dim, num_heads, num_kv_heads, ffn_hidden_dim, and num_offsets must be > 0."
            )
        self.model_dim, self.num_offsets = model_dim, num_offsets
        self.share_weights = bool(share_weights)
        self.loop_counts = _resolve_loop_counts(num_offsets, self.share_weights, loop_counts)
        self.use_gradient_checkpointing = bool(use_gradient_checkpointing)
        stage_kw: dict[str, Any] = dict(
            model_dim=model_dim, num_heads=num_heads, num_kv_heads=num_kv_heads,
            ffn_hidden_dim=ffn_hidden_dim, use_qk_norm=use_qk_norm, use_rope=use_rope,
            max_seq_len=max_seq_len, rope_base=rope_base, norm_eps=norm_eps, dropout=dropout,
            use_bias=use_bias, flash_attention=flash_attention,
            use_fused_projections=use_fused_projections, rope=rope,
        )
        self._init_stages(stage_kw)

    def _init_stages(self, stage_kw: dict[str, Any]) -> None:
        """Create either one shared stage with zero-init embeddings or ``num_offsets`` stages."""
        if self.share_weights:
            self.stages = None
            self.shared_stage = DeepSeekMtpStage(**stage_kw)
            self.offset_embed = nn.Embedding(self.num_offsets, self.model_dim)
            self.loop_embed = nn.Embedding(max(self.loop_counts), self.model_dim)
            # Zero-init conditioning keeps step 0 equivalent to an unshifted MTP stage.
            nn.init.zeros_(self.offset_embed.weight)
            nn.init.zeros_(self.loop_embed.weight)
            return
        self.stages = nn.ModuleList([DeepSeekMtpStage(**stage_kw) for _ in range(self.num_offsets)])
        self.shared_stage = None
        self.offset_embed = None
        self.loop_embed = None

    def set_rope(self, rope: RotaryEmbedding) -> None:
        """Assign a shared ``RotaryEmbedding`` instance across all MTP stage(s)."""
        if self.shared_stage is not None:
            self.shared_stage.set_rope(rope)
            return
        assert self.stages is not None
        for stage in self.stages:
            stage.set_rope(rope)  # type: ignore[operator]

    def set_mtp_gradient_checkpointing(self, enabled: bool) -> None:
        """Enable or disable per-stage activation checkpointing inside this MTP head only."""
        self.use_gradient_checkpointing = bool(enabled)

    def _run_stage(
        self, stage: DeepSeekMtpStage, prev_hidden: Tensor, shifted_embed: Tensor,
        num_loops: int, offset_vec: Tensor | None,
    ) -> Tensor:
        """Execute one MTP stage with optional non-reentrant activation checkpointing."""
        use_ckpt = self.use_gradient_checkpointing and self.training and torch.is_grad_enabled()
        loop_embed = self.loop_embed
        if not use_ckpt:
            return stage(
                prev_hidden, shifted_embed, num_loops=num_loops,
                loop_embed=loop_embed, offset_vec=offset_vec,
            )  # (B, T, D)

        def _fn(h: Tensor, e: Tensor, ov: Tensor | None = None) -> Tensor:
            return stage(h, e, num_loops=num_loops, loop_embed=loop_embed, offset_vec=ov)

        if offset_vec is not None:
            return checkpoint(_fn, prev_hidden, shifted_embed, offset_vec, use_reentrant=False)
        return checkpoint(_fn, prev_hidden, shifted_embed, use_reentrant=False)

    def forward(self, hidden_states: Tensor, token_embeddings: Tensor) -> dict[int, Tensor]:
        """Return ``{offset: hidden_states (B, T, D)}`` for offsets ``2 .. num_offsets + 1``."""
        # Step 1: validate 3-D inputs with identical shape.
        if hidden_states.ndim != 3 or hidden_states.shape != token_embeddings.shape:
            raise ValueError(
                f"Expected matching 3-D hidden_states and token_embeddings, got "
                f"{tuple(hidden_states.shape)} and {tuple(token_embeddings.shape)}."
            )
        # Step 2: walk offsets 2..num_offsets+1, keeping static shape (B, T, D).
        seq_len, dim = hidden_states.shape[1], hidden_states.shape[2]
        prev_hidden = hidden_states  # (B, T, D)
        outputs: dict[int, Tensor] = {}
        for stage_idx in range(self.num_offsets):
            offset = stage_idx + 2
            shift = offset - 1
            if shift >= seq_len:
                break
            shifted_embed = _shift_embeddings(token_embeddings, shift)  # (B, T, D)
            stage = (
                self.shared_stage if self.shared_stage is not None
                else self.stages[stage_idx]  # type: ignore[index]
            )
            offset_vec = (
                self.offset_embed.weight[stage_idx].view(1, 1, dim)  # (1, 1, D)
                if self.offset_embed is not None else None
            )
            cur_hidden = self._run_stage(
                stage, prev_hidden, shifted_embed, self.loop_counts[stage_idx], offset_vec  # type: ignore[arg-type]
            )  # (B, T, D)
            outputs[offset] = cur_hidden
            prev_hidden = cur_hidden  # (B, T, D)
        # Step 3: return int-keyed offset map {offset: (B, T, D)}.
        return outputs
