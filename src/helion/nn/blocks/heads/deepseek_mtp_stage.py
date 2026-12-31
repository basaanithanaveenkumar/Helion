"""Single DeepSeek-V3 sequential Multi-Token Prediction (MTP) Transformer stage."""

from collections.abc import Callable

import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.checkpoint import checkpoint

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

    input_ports = (PortSpec("prev_hidden", ("B", "T", "D"), "floating"), PortSpec("shifted_embed", ("B", "T", "D"), "floating"))  # noqa: E501
    output_ports = (PortSpec("output", ("B", "T", "D"), "floating"),)

    def __init__(
        self, model_dim: int, num_heads: int, num_kv_heads: int, ffn_hidden_dim: int,
        num_layers: int = 1, use_qk_norm: bool = True, use_rope: bool = True,
        max_seq_len: int = 8192, rope_base: float = 10000.0, norm_eps: float = 1e-6,
        dropout: float = 0.0, use_bias: bool = False, flash_attention: str = "auto",
        use_fused_projections: bool = True, rope: RotaryEmbedding | None = None,
        use_elr_cond: bool = False, d_cond: int = 256, low_rank: int = 256, offset_dim: int = 0,
        use_moe: bool = False, num_routed_experts: int = 8, num_shared_experts: int = 1,
        top_k: int = 2, expert_hidden_dim: int = 1024, moe_max_loops: int = 1,
        use_gradient_checkpointing: bool = False,
    ) -> None:
        """Validate dimensions and build norms, projection, and ``num_layers`` MTP layers."""
        super().__init__()
        if isinstance(num_layers, bool) or not isinstance(num_layers, int) or num_layers < 1:
            raise ValueError(f"num_layers must be an int >= 1 (not bool), got {num_layers!r}.")
        if isinstance(offset_dim, bool) or not isinstance(offset_dim, int) or offset_dim < 0:
            raise ValueError(f"offset_dim must be an int >= 0 (not bool), got {offset_dim!r}.")
        if min(model_dim, num_heads, num_kv_heads, ffn_hidden_dim, max_seq_len) <= 0:
            raise ValueError("model_dim, heads, ffn_hidden_dim, and max_seq_len must be > 0.")
        if norm_eps <= 0.0:
            raise ValueError(f"norm_eps must be > 0, got {norm_eps}.")
        self.model_dim, self.ffn_hidden_dim, self.num_layers = model_dim, ffn_hidden_dim, num_layers
        self.offset_dim, self.use_elr_cond, self.use_moe = offset_dim, bool(use_elr_cond), bool(use_moe)  # noqa: E501
        self.use_gradient_checkpointing = bool(use_gradient_checkpointing)
        self.last_expert_loads: list[Tensor] = []
        self._active_load_acc: list[list[Tensor]] | None = None
        self._active_aux_acc: list[Tensor] | None = None
        self.hidden_norm, self.embed_norm = RMSNorm(model_dim, eps=norm_eps), RMSNorm(model_dim, eps=norm_eps)  # noqa: E501
        self.proj = nn.Linear(2 * model_dim + offset_dim, model_dim, bias=use_bias)
        layer_kw = dict(
            model_dim=model_dim, num_heads=num_heads, num_kv_heads=num_kv_heads, dropout=dropout,
            ffn_hidden_dim=ffn_hidden_dim, use_qk_norm=use_qk_norm, use_rope=use_rope, rope=rope,
            max_seq_len=max_seq_len, rope_base=rope_base, norm_eps=norm_eps, use_bias=use_bias,
            flash_attention=flash_attention, use_fused_projections=use_fused_projections,
            use_elr_cond=use_elr_cond, d_cond=d_cond, low_rank=low_rank, use_moe=use_moe,
            num_routed_experts=num_routed_experts, num_shared_experts=num_shared_experts,
            top_k=top_k, expert_hidden_dim=expert_hidden_dim, moe_max_loops=moe_max_loops,
        )
        self.layers = nn.ModuleList([DeepSeekMtpLayer(**layer_kw) for _ in range(num_layers)])  # type: ignore[arg-type]  # noqa: E501
        self.out_norm = RMSNorm(model_dim, eps=norm_eps)

    def set_rope(self, rope: RotaryEmbedding) -> None:
        """Assign a shared ``RotaryEmbedding`` instance to every layer in this stage."""
        for layer in self.layers:
            layer.set_rope(rope)  # type: ignore[operator]

    def fuse_inputs(
        self, prev_hidden: Tensor, shifted_embed: Tensor, offset_vec: Tensor | None = None
    ) -> Tensor:
        """Normalize streams, optionally concatenate ``offset_vec``, and project to ``D``."""
        # Step 1: normalize streams before concatenation (DeepSeek-V3 Eq. 21).
        h_norm, e_norm = self.hidden_norm(prev_hidden), self.embed_norm(shifted_embed)  # (B, T, D)
        if self.offset_dim == 0:
            return self.proj(torch.cat([h_norm, e_norm], dim=-1))  # (B, T, D)
        # Step 2: validate, broadcast, and concatenate offset conditioning vector.
        if offset_vec is None or offset_vec.shape[-1] != self.offset_dim:
            raise ValueError(f"Expected offset_vec with last dim {self.offset_dim}, got {None if offset_vec is None else tuple(offset_vec.shape)}.")  # noqa: E501
        o_exp = offset_vec.to(device=prev_hidden.device, dtype=prev_hidden.dtype).expand(*prev_hidden.shape[:2], self.offset_dim)  # (B, T, O)  # noqa: E501
        return self.proj(torch.cat([h_norm, e_norm, o_exp], dim=-1))  # (B, T, D)

    def apply_block(self, tokens: Tensor, cond: Tensor | None = None) -> Tensor:
        """Apply all ``num_layers`` layers, recording MoE loads/aux when active."""
        hidden = tokens  # (B, T, D)
        for idx, layer in enumerate(self.layers):
            hidden = layer(hidden, cond=cond)  # (B, T, D)
            if self.use_moe and self._active_load_acc is not None and layer.last_expert_load is not None:  # noqa: E501
                self._active_load_acc[idx].append(layer.last_expert_load)  # type: ignore[arg-type]
            if self.use_moe and self._active_aux_acc is not None and layer.last_seq_aux_loss is not None:  # noqa: E501
                self._active_aux_acc.append(layer.last_seq_aux_loss)  # type: ignore[arg-type]
        return hidden  # (B, T, D)

    def _ckpt_loop(self, step_fn: Callable[..., Tensor], *args: Tensor | None) -> Tensor:
        """Run one loop iteration under non-reentrant checkpointing, preserving MoE aux."""
        def _wrapped(*t_args: Tensor | None) -> Tensor | tuple[Tensor, Tensor]:
            if not self.use_moe:
                return step_fn(*t_args)
            step_aux: list[Tensor] = []
            prev_aux, self._active_aux_acc = self._active_aux_acc, step_aux
            try:
                next_state = step_fn(*t_args)  # (B, T, D)
            finally:
                self._active_aux_acc = prev_aux
                for layer in self.layers:
                    layer.last_seq_aux_loss = None  # type: ignore[assignment]
            return next_state, torch.stack(step_aux).mean() if step_aux else next_state.new_zeros(())  # noqa: E501

        res = checkpoint(_wrapped, *args, use_reentrant=False)
        if not self.use_moe:
            assert isinstance(res, Tensor)
            return res
        assert isinstance(res, tuple)
        if self._active_aux_acc is not None:
            self._active_aux_acc.append(res[1])
        return res[0]

    def _run_standard_loops(self, base: Tensor, num_loops: int, loop_embed: nn.Embedding | None) -> Tensor:  # noqa: E501
        """Run ``num_loops`` unconditioned passes with ``0.5 * (state + base)`` anchor blending."""
        ckpt = self.use_gradient_checkpointing and self.training and torch.is_grad_enabled() and num_loops > 1  # noqa: E501
        state: Tensor | None = None
        for loop_idx in range(num_loops):
            def _step(s: Tensor | None, b: Tensor, idx: int = loop_idx) -> Tensor:
                step_in = b if idx == 0 else 0.5 * (s + b)  # type: ignore[operator]
                step_in = step_in + loop_embed.weight[idx].view(1, 1, -1) if loop_embed is not None else step_in  # noqa: E501
                return self.apply_block(step_in)  # (B, T, D)
            state = self._ckpt_loop(_step, state, base) if ckpt else _step(state, base)  # (B, T, D)
        assert state is not None
        return state  # (B, T, D)

    def _run_elr_loops(
        self, base: Tensor, num_loops: int, loop_conditioner: LoopConditioner,
        entry_modulation: EntryModulation | None, adaptive_delta: AdaptiveDeltaUpdate,
        stage_index: int, total_stages: int, offset_cond: Tensor | None = None,
    ) -> Tensor:
        """Run ELR-conditioned stage pass(es) for looped or chained MTP modes."""
        if entry_modulation is None and num_loops == 1:
            c_i = loop_conditioner(stage_index + 1, total_stages)  # (1, 1, C)
            c_i = c_i + offset_cond if offset_cond is not None else c_i  # (1, 1, C)
            return adaptive_delta(base, self.apply_block(base, cond=c_i), base, c_i, loop_idx=1)
        if entry_modulation is None:
            raise ValueError("entry_modulation is required when num_loops > 1 in ELR mode.")
        entry_mod = entry_modulation
        ckpt = self.use_gradient_checkpointing and self.training and torch.is_grad_enabled() and num_loops > 1  # noqa: E501
        state = base  # (B, T, D)
        for loop_idx in range(1, num_loops + 1):
            def _step(s: Tensor, b: Tensor, oc: Tensor | None, idx: int = loop_idx) -> Tensor:
                c_i = loop_conditioner(idx, num_loops)  # (1, 1, C)
                c_i = c_i + oc if oc is not None else c_i  # (1, 1, C)
                s_tilde = s + b  # (B, T, D)
                z_i = entry_mod(s_tilde, b, c_i, loop_idx=idx)  # (B, T, D)
                cand = self.apply_block(z_i, cond=c_i)  # (B, T, D)
                return adaptive_delta(s, cand, s_tilde, c_i, loop_idx=idx)  # (B, T, D)
            state = self._ckpt_loop(_step, state, base, offset_cond) if ckpt else _step(state, base, offset_cond)  # noqa: E501
        return state  # (B, T, D)

    def forward(
        self, prev_hidden: Tensor, shifted_embed: Tensor, num_loops: int = 1,
        loop_embed: nn.Embedding | None = None, offset_vec: Tensor | None = None,
        loop_conditioner: LoopConditioner | None = None, entry_modulation: EntryModulation | None = None,  # noqa: E501
        adaptive_delta: AdaptiveDeltaUpdate | None = None, stage_index: int = 0,
        total_stages: int = 1, offset_cond: Tensor | None = None, return_aux: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Return hidden states ``(B, T, D)``, or ``(hidden, aux_loss)`` when ``return_aux``."""
        if isinstance(num_loops, bool) or not isinstance(num_loops, int) or num_loops < 1:
            raise ValueError(f"num_loops must be an int >= 1 (not bool), got {num_loops!r}.")
        if prev_hidden.ndim != 3 or prev_hidden.shape != shifted_embed.shape:
            raise ValueError(f"Expected matching 3-D inputs, got {tuple(prev_hidden.shape)} and {tuple(shifted_embed.shape)}.")  # noqa: E501
        if (loop_conditioner is None) != (adaptive_delta is None):
            raise ValueError("loop_conditioner and adaptive_delta must both be provided or None.")
        # Step 1: fuse previous hidden state and shifted next-token embedding.
        base = self.fuse_inputs(prev_hidden, shifted_embed, offset_vec=offset_vec if self.offset_dim > 0 else None)  # (B, T, D)  # noqa: E501
        base = base + offset_vec if self.offset_dim == 0 and offset_vec is not None else base
        # Step 2: run either ELR-conditioned or standard anchor-blend recurrence.
        load_acc: list[list[Tensor]] | None = [[] for _ in range(self.num_layers)] if self.use_moe else None  # noqa: E501
        aux_acc: list[Tensor] | None = [] if self.use_moe else None
        self._active_load_acc, self._active_aux_acc = load_acc, aux_acc
        try:
            state = (
                self._run_elr_loops(base, num_loops, loop_conditioner, entry_modulation, adaptive_delta, stage_index, total_stages, offset_cond)  # noqa: E501
                if loop_conditioner is not None and adaptive_delta is not None
                else self._run_standard_loops(base, num_loops, loop_embed)
            )  # (B, T, D)
        finally:
            self._active_load_acc, self._active_aux_acc = None, None
            for layer in self.layers:
                layer.last_seq_aux_loss = None  # type: ignore[assignment]
        # Step 3: normalize output and aggregate MoE diagnostics across loops/layers.
        out = self.out_norm(state)  # (B, T, D)
        if not self.use_moe:
            return out
        self.last_expert_loads = [torch.stack(ls).mean(dim=0) for ls in load_acc or () if ls]
        return (out, torch.stack(aux_acc).mean() if aux_acc else out.new_zeros(())) if return_aux else out  # noqa: E501
