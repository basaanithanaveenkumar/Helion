"""DeepSeek-V3 sequential MTP head supporting chained, looped, ELR, and MoE modes."""

from typing import Any

import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import BLOCKS
from helion.nn.blocks.heads.deepseek_mtp_stage import DeepSeekMtpStage
from helion.nn.layers.looping.adaptive_delta_update import AdaptiveDeltaUpdate
from helion.nn.layers.looping.entry_modulation import EntryModulation
from helion.nn.layers.looping.loop_conditioner import LoopConditioner
from helion.nn.layers.looping.offset_conditioner import OffsetConditioner
from helion.nn.layers.positional.rotary_embedding import RotaryEmbedding


def _resolve_loop_counts(
    num_offsets: int, share_weights: bool, loop_counts: list[int] | None
) -> list[int]:
    """Validate explicit ``loop_counts`` or return mode-specific defaults."""
    if loop_counts is None:
        return [i + 2 for i in range(num_offsets)] if share_weights else [1] * num_offsets
    if len(loop_counts) != num_offsets:
        raise ValueError(f"loop_counts length {len(loop_counts)} != num_offsets={num_offsets}.")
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

    stages: nn.ModuleList | None
    shared_stage: DeepSeekMtpStage | None
    offset_embed: nn.Embedding | OffsetConditioner | None

    def __init__(
        self, model_dim: int, num_heads: int, num_kv_heads: int, ffn_hidden_dim: int,
        num_offsets: int = 5, num_layers_per_stage: int = 1, share_weights: bool = False,
        loop_counts: list[int] | None = None, use_qk_norm: bool = True,
        use_rope: bool = True, max_seq_len: int = 8192, rope_base: float = 10000.0,
        norm_eps: float = 1e-6, dropout: float = 0.0, use_bias: bool = False,
        flash_attention: str = "auto", use_fused_projections: bool = True,
        rope: RotaryEmbedding | None = None, use_gradient_checkpointing: bool = False,
        use_elr: bool = False, d_cond: int = 256, low_rank: int = 256,
        entry_shift: bool = True, loop1_scale: float = 1.0,
        offset_dim: int = 0, offset_emb_dim: int = 128, use_moe: bool = False,
        num_routed_experts: int = 8, num_shared_experts: int = 1,
        top_k: int = 2, expert_hidden_dim: int = 1024,
    ) -> None:
        """Validate config and construct unrolled, shared, ELR, or MoE MTP stages."""
        super().__init__()
        if isinstance(num_layers_per_stage, bool) or not isinstance(num_layers_per_stage, int) or num_layers_per_stage < 1:  # noqa: E501
            raise ValueError(f"num_layers_per_stage must be int >= 1, got {num_layers_per_stage!r}.")  # noqa: E501
        if min(model_dim, num_heads, num_kv_heads, ffn_hidden_dim, num_offsets) <= 0:
            raise ValueError("model_dim, heads, ffn_hidden_dim, and num_offsets must be > 0.")
        self.model_dim, self.num_offsets, self.norm_eps = model_dim, num_offsets, norm_eps
        self.num_layers_per_stage, self.use_gradient_checkpointing = num_layers_per_stage, bool(use_gradient_checkpointing)  # noqa: E501
        self.share_weights, self.use_elr, self.use_moe = bool(share_weights), bool(use_elr), bool(use_moe)  # noqa: E501
        self.offset_dim, self.offset_emb_dim, self.d_cond, self.low_rank = offset_dim, offset_emb_dim, d_cond, low_rank  # noqa: E501
        self.entry_shift, self.loop1_scale = bool(entry_shift), float(loop1_scale)
        self.loop_counts = _resolve_loop_counts(num_offsets, self.share_weights, loop_counts)
        self.last_aux_loss: Tensor | None = None
        self.last_expert_loads: list[Tensor] = []
        stage_kw: dict[str, Any] = dict(
            model_dim=model_dim, num_heads=num_heads, num_kv_heads=num_kv_heads,
            ffn_hidden_dim=ffn_hidden_dim, num_layers=num_layers_per_stage, dropout=dropout,
            use_qk_norm=use_qk_norm, use_rope=use_rope, max_seq_len=max_seq_len, rope=rope,
            rope_base=rope_base, norm_eps=norm_eps, use_bias=use_bias, d_cond=d_cond,
            flash_attention=flash_attention, use_fused_projections=use_fused_projections,
            use_elr_cond=self.use_elr, low_rank=low_rank, offset_dim=offset_dim, top_k=top_k,
            use_moe=self.use_moe, num_routed_experts=num_routed_experts,
            num_shared_experts=num_shared_experts, expert_hidden_dim=expert_hidden_dim,
            moe_max_loops=max(self.loop_counts),
            use_gradient_checkpointing=self.use_gradient_checkpointing,
        )
        self._init_stages(stage_kw)
        self._init_conditioning()

    def _init_stages(self, stage_kw: dict[str, Any]) -> None:
        """Create either one shared stage or ``num_offsets`` independent stages."""
        if self.share_weights:
            self.stages, self.shared_stage = None, DeepSeekMtpStage(**stage_kw)
            return
        self.stages = nn.ModuleList([DeepSeekMtpStage(**stage_kw) for _ in range(self.num_offsets)])
        self.shared_stage = None

    def _init_conditioning(self) -> None:
        """Create offset/loop embeddings or ``OffsetConditioner`` and optional ELR modules."""
        self.offset_embed, self.loop_embed = None, None
        if self.share_weights:
            if self.offset_dim > 0:
                self.offset_embed = OffsetConditioner(self.offset_dim, self.d_cond, self.offset_emb_dim, self.norm_eps)  # noqa: E501
            else:
                self.offset_embed = nn.Embedding(self.num_offsets, self.model_dim)
                nn.init.zeros_(self.offset_embed.weight)
            if not self.use_elr:
                self.loop_embed = nn.Embedding(max(self.loop_counts), self.model_dim)
                nn.init.zeros_(self.loop_embed.weight)
        self.loop_conditioner = self.entry_modulation = self.adaptive_delta = None
        if not self.use_elr:
            return
        max_k = max(self.loop_counts)
        k_max = max_k if self.share_weights else max(max_k, self.num_offsets)
        self.loop_conditioner = LoopConditioner(d_cond=self.d_cond, max_loops=k_max)
        self.adaptive_delta = AdaptiveDeltaUpdate(model_dim=self.model_dim, d_cond=self.d_cond)
        if self.share_weights or max_k > 1:
            self.entry_modulation = EntryModulation(self.model_dim, self.d_cond, loop1_scale=self.loop1_scale, use_shift=self.entry_shift)  # noqa: E501

    def set_rope(self, rope: RotaryEmbedding) -> None:
        """Assign a shared ``RotaryEmbedding`` instance across all MTP stage(s)."""
        if self.shared_stage is not None:
            self.shared_stage.set_rope(rope)
            return
        assert self.stages is not None
        for stage in self.stages:
            stage.set_rope(rope)  # type: ignore[operator]

    def set_mtp_gradient_checkpointing(self, enabled: bool) -> None:
        """Enable or disable activation checkpointing across this MTP head and its stage(s)."""
        flag = bool(enabled)
        self.use_gradient_checkpointing = flag
        targets = (self.shared_stage,) if self.shared_stage is not None else tuple(self.stages or ())  # noqa: E501
        for stage in targets:
            if isinstance(stage, DeepSeekMtpStage):
                stage.use_gradient_checkpointing = flag

    def _run_stage(
        self, stage: DeepSeekMtpStage, prev_hidden: Tensor, shifted_embed: Tensor,
        num_loops: int, offset_vec: Tensor | None, offset_cond: Tensor | None, stage_idx: int,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Run one stage; checkpoint whole stage only if num_loops == 1 (else per-loop)."""
        use_ckpt = self.use_gradient_checkpointing and self.training and torch.is_grad_enabled() and num_loops == 1  # noqa: E501
        st_kw: dict[str, Any] = dict(
            num_loops=num_loops, loop_embed=self.loop_embed, loop_conditioner=self.loop_conditioner,
            entry_modulation=self.entry_modulation, adaptive_delta=self.adaptive_delta,
            stage_index=stage_idx, total_stages=self.num_offsets, return_aux=self.use_moe,
        )
        if use_ckpt:
            def _fn(h: Tensor, e: Tensor, ov: Tensor | None = None, oc: Tensor | None = None) -> Any:  # noqa: E501
                return stage(h, e, offset_vec=ov, offset_cond=oc, **st_kw)
            args: tuple[Tensor, ...] = (prev_hidden, shifted_embed)
            if offset_vec is not None:
                args = (*args, offset_vec, offset_cond) if offset_cond is not None else (*args, offset_vec)  # noqa: E501
            return checkpoint(_fn, *args, use_reentrant=False)
        return stage(prev_hidden, shifted_embed, offset_vec=offset_vec, offset_cond=offset_cond, **st_kw)  # noqa: E501

    def forward(self, hidden_states: Tensor, token_embeddings: Tensor) -> dict[int, Tensor]:
        """Return ``{offset: hidden_states (B, T, D)}`` for offsets ``2 .. num_offsets + 1``."""
        # Step 1: validate 3-D inputs with identical shape.
        if hidden_states.ndim != 3 or hidden_states.shape != token_embeddings.shape:
            raise ValueError(f"Expected matching 3-D inputs, got {tuple(hidden_states.shape)} and {tuple(token_embeddings.shape)}.")  # noqa: E501
        # Step 2: walk offsets 2..num_offsets+1, aggregating optional MoE aux & loads.
        seq_len, dim, prev_hidden, outputs = hidden_states.shape[1], hidden_states.shape[2], hidden_states, {}  # (B, T, D)  # noqa: E501
        aux_terms: list[Tensor] = []
        load_lists: list[list[Tensor]] = []
        for stage_idx in range(self.num_offsets):
            shift = stage_idx + 1
            if shift >= seq_len:
                break
            shifted_embed = _shift_embeddings(token_embeddings, shift)  # (B, T, D)
            stage: DeepSeekMtpStage = self.shared_stage if self.shared_stage is not None else self.stages[stage_idx]  # type: ignore[index,assignment]  # noqa: E501
            if isinstance(self.offset_embed, OffsetConditioner):
                offset_vec, offset_cond = self.offset_embed(stage_idx, self.num_offsets)  # (1,1,O),(1,1,C)  # noqa: E501
            elif self.offset_embed is not None:
                offset_vec, offset_cond = self.offset_embed.weight[stage_idx].view(1, 1, dim), None  # (1, 1, D)  # noqa: E501
            else:
                offset_vec, offset_cond = None, None
            res = self._run_stage(stage, prev_hidden, shifted_embed, self.loop_counts[stage_idx], offset_vec, offset_cond, stage_idx)  # noqa: E501
            cur_hidden, stage_aux = res if isinstance(res, tuple) else (res, None)  # (B, T, D), ()
            if stage_aux is not None:
                aux_terms.append(stage_aux)
            if self.use_moe and stage.last_expert_loads:
                load_lists = load_lists or [[] for _ in stage.last_expert_loads]
                for i, load_t in enumerate(stage.last_expert_loads):
                    load_lists[i].append(load_t)
            outputs[shift + 1], prev_hidden = cur_hidden, cur_hidden  # (B, T, D)
        # Step 3: publish averaged MoE diagnostics and return int-keyed offset map.
        self.last_aux_loss = torch.stack(aux_terms).mean() if aux_terms else None
        self.last_expert_loads = [torch.stack(ls).mean(dim=0) for ls in load_lists if ls]
        return outputs
