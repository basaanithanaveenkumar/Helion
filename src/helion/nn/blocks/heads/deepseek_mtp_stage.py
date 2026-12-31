"""Single DeepSeek-V3 sequential Multi-Token Prediction (MTP) Transformer stage."""

import torch
import torch.nn as nn
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import BLOCKS
from helion.nn.blocks.heads.deepseek_mtp_layer import DeepSeekMtpLayer
from helion.nn.layers.looping.adaptive_delta_update import AdaptiveDeltaUpdate
from helion.nn.layers.looping.entry_modulation import EntryModulation
from helion.nn.layers.looping.loop_conditioner import LoopConditioner
from helion.nn.layers.normalization.rms_norm import RMSNorm
from helion.nn.layers.positional.rotary_embedding import RotaryEmbedding


@BLOCKS.register("deepseek_mtp_stage")
class DeepSeekMtpStage(nn.Module):
    """Fuses previous hidden state and shifted embedding through ``num_layers`` causal blocks."""

    input_ports = (
        PortSpec("prev_hidden", ("B", "T", "D"), "floating"),
        PortSpec("shifted_embed", ("B", "T", "D"), "floating"),
    )
    output_ports = (PortSpec("output", ("B", "T", "D"), "floating"),)

    model_dim: int
    ffn_hidden_dim: int
    num_layers: int
    use_elr_cond: bool
    hidden_norm: RMSNorm
    embed_norm: RMSNorm
    proj: nn.Linear
    layers: nn.ModuleList
    out_norm: RMSNorm

    def __init__(
        self, model_dim: int, num_heads: int, num_kv_heads: int, ffn_hidden_dim: int,
        num_layers: int = 1, use_qk_norm: bool = True, use_rope: bool = True,
        max_seq_len: int = 8192, rope_base: float = 10000.0, norm_eps: float = 1e-6,
        dropout: float = 0.0, use_bias: bool = False, flash_attention: str = "auto",
        use_fused_projections: bool = True, rope: RotaryEmbedding | None = None,
        use_elr_cond: bool = False, d_cond: int = 256, low_rank: int = 256,
    ) -> None:
        """Validate dimensions and build norms, 2D->D projection, and ``num_layers`` layers."""
        super().__init__()
        if isinstance(num_layers, bool) or not isinstance(num_layers, int) or num_layers < 1:
            raise ValueError(f"num_layers must be an int >= 1 (not bool), got {num_layers!r}.")
        if min(model_dim, num_heads, num_kv_heads, ffn_hidden_dim, max_seq_len) <= 0:
            raise ValueError(
                "model_dim, num_heads, num_kv_heads, ffn_hidden_dim, and max_seq_len must be > 0."
            )
        if norm_eps <= 0.0:
            raise ValueError(f"norm_eps must be > 0, got {norm_eps}.")
        self.model_dim = model_dim
        self.ffn_hidden_dim = ffn_hidden_dim
        self.num_layers = num_layers
        self.use_elr_cond = bool(use_elr_cond)
        self.hidden_norm = RMSNorm(model_dim, eps=norm_eps)
        self.embed_norm = RMSNorm(model_dim, eps=norm_eps)
        self.proj = nn.Linear(2 * model_dim, model_dim, bias=use_bias)
        self.layers = nn.ModuleList([
            DeepSeekMtpLayer(
                model_dim=model_dim, num_heads=num_heads, num_kv_heads=num_kv_heads,
                ffn_hidden_dim=ffn_hidden_dim, use_qk_norm=use_qk_norm, use_rope=use_rope,
                max_seq_len=max_seq_len, rope_base=rope_base, norm_eps=norm_eps,
                dropout=dropout, use_bias=use_bias, flash_attention=flash_attention,
                use_fused_projections=use_fused_projections, rope=rope,
                use_elr_cond=use_elr_cond, d_cond=d_cond, low_rank=low_rank,
            )
            for _ in range(num_layers)
        ])
        self.out_norm = RMSNorm(model_dim, eps=norm_eps)

    def set_rope(self, rope: RotaryEmbedding) -> None:
        """Assign a shared ``RotaryEmbedding`` instance to every layer in this stage."""
        for layer in self.layers:
            layer.set_rope(rope)  # type: ignore[operator]

    def fuse_inputs(self, prev_hidden: Tensor, shifted_embed: Tensor) -> Tensor:
        """Normalize ``prev_hidden`` and ``shifted_embed``, concatenate, and project ``2D -> D``."""
        # Step 1: normalize both streams before concatenation (DeepSeek-V3 Eq. 21).
        h_norm = self.hidden_norm(prev_hidden)  # (B, T, D)
        e_norm = self.embed_norm(shifted_embed)  # (B, T, D)
        # Step 2: concatenate along hidden dim and linearly project 2D -> D.
        fused = torch.cat([h_norm, e_norm], dim=-1)  # (B, T, 2D)
        return self.proj(fused)  # (B, T, D)

    def apply_block(self, tokens: Tensor, cond: Tensor | None = None) -> Tensor:
        """Apply all ``num_layers`` ``DeepSeekMtpLayer`` modules sequentially."""
        hidden = tokens  # (B, T, D)
        for layer in self.layers:
            hidden = layer(hidden, cond=cond)  # (B, T, D)
        return hidden  # (B, T, D)

    def _run_standard_loops(
        self, base: Tensor, num_loops: int, loop_embed: nn.Embedding | None
    ) -> Tensor:
        """Run ``num_loops`` unconditioned passes with ``0.5 * (state + base)`` anchor blending."""
        state: Tensor | None = None
        for loop_idx in range(num_loops):
            step_in = base if loop_idx == 0 else 0.5 * (state + base)  # type: ignore[operator]
            if loop_embed is not None:
                step_vec = loop_embed.weight[loop_idx].view(1, 1, -1)  # (1, 1, D)
                step_in = step_in + step_vec  # (B, T, D)
            state = self.apply_block(step_in)  # (B, T, D)
        assert state is not None
        return state  # (B, T, D)

    def _run_elr_loops(
        self, base: Tensor, num_loops: int, loop_conditioner: LoopConditioner,
        entry_modulation: EntryModulation | None, adaptive_delta: AdaptiveDeltaUpdate,
        stage_index: int, total_stages: int,
    ) -> Tensor:
        """Run ELR-conditioned stage pass(es) for looped or chained MTP modes."""
        if entry_modulation is None and num_loops == 1:
            # Chained ELR: position-conditioned single block with pi=1 delta transition.
            c_i = loop_conditioner(stage_index + 1, total_stages)  # (1, 1, C)
            candidate = self.apply_block(base, cond=c_i)  # (B, T, D)
            return adaptive_delta(base, candidate, base, c_i, loop_idx=1)  # (B, T, D)
        if entry_modulation is None:
            raise ValueError("entry_modulation is required when num_loops > 1 in ELR mode.")
        state = base  # (B, T, D)
        for loop_idx in range(1, num_loops + 1):
            c_i = loop_conditioner(loop_idx, num_loops)  # (1, 1, C)
            s_tilde = state + base  # (B, T, D)
            z_i = entry_modulation(s_tilde, base, c_i, loop_idx=loop_idx)  # (B, T, D)
            candidate = self.apply_block(z_i, cond=c_i)  # (B, T, D)
            state = adaptive_delta(state, candidate, s_tilde, c_i, loop_idx=loop_idx)  # (B, T, D)
        return state  # (B, T, D)

    def forward(
        self, prev_hidden: Tensor, shifted_embed: Tensor, num_loops: int = 1,
        loop_embed: nn.Embedding | None = None, offset_vec: Tensor | None = None,
        loop_conditioner: LoopConditioner | None = None,
        entry_modulation: EntryModulation | None = None,
        adaptive_delta: AdaptiveDeltaUpdate | None = None,
        stage_index: int = 0, total_stages: int = 1,
    ) -> Tensor:
        """Return refined hidden states ``(B, T, D)`` after ``num_loops`` block passes."""
        if isinstance(num_loops, bool) or not isinstance(num_loops, int) or num_loops < 1:
            raise ValueError(f"num_loops must be an int >= 1 (not bool), got {num_loops!r}.")
        if prev_hidden.ndim != 3 or prev_hidden.shape != shifted_embed.shape:
            raise ValueError(
                f"Expected matching 3-D prev_hidden and shifted_embed, got "
                f"{tuple(prev_hidden.shape)} and {tuple(shifted_embed.shape)}."
            )
        if (loop_conditioner is None) != (adaptive_delta is None):
            raise ValueError("loop_conditioner and adaptive_delta must both be provided or None.")
        # Step 1: fuse previous hidden state and shifted next-token embedding.
        anchor = self.fuse_inputs(prev_hidden, shifted_embed)  # (B, T, D)
        # Step 2: optionally add per-offset conditioning vector.
        base = anchor + offset_vec if offset_vec is not None else anchor  # (B, T, D)
        # Step 3: run either ELR-conditioned or standard anchor-blend recurrence.
        if loop_conditioner is not None and adaptive_delta is not None:
            state = self._run_elr_loops(
                base, num_loops, loop_conditioner, entry_modulation,
                adaptive_delta, stage_index, total_stages,
            )  # (B, T, D)
        else:
            state = self._run_standard_loops(base, num_loops, loop_embed)  # (B, T, D)
        # Step 4: normalize stage output before chaining or scoring.
        return self.out_norm(state)  # (B, T, D)
