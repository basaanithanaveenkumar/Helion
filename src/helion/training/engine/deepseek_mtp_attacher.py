"""Attaches a configured ``DeepSeekMtpHead`` onto an existing ``GraphModule`` without breakage."""

from typing import Any

import torch
import torch.nn as nn

from helion.core.nodes.graph_module import GraphModule
from helion.core.ports.port_spec import PortSpec
from helion.core.ports.port_validator import PortValidator
from helion.nn.blocks.heads.deepseek_mtp_head import DeepSeekMtpHead
from helion.nn.layers.attention.grouped_query_attention import GroupedQueryAttention
from helion.nn.layers.attention.sliding_window_attention import SlidingWindowAttention
from helion.nn.layers.positional.rotary_embedding import RotaryEmbedding
from helion.training.engine.deepseek_mtp_config import DeepSeekMtpConfig


def _infer_attn_spec(
    model: nn.Module,
) -> tuple[int, int, int, int, float, RotaryEmbedding | None]:
    """Infer ``(model_dim, num_heads, num_kv_heads, max_seq_len, rope_base, rope)`` from trunk."""
    for mod in model.modules():
        if isinstance(mod, (GroupedQueryAttention, SlidingWindowAttention)):
            rope = getattr(mod, "rope", None)
            max_seq = int(getattr(rope, "max_seq_len", 8192)) if rope is not None else 8192
            base = float(getattr(rope, "base", 10000.0)) if rope is not None else 10000.0
            return (
                int(mod.model_dim), int(mod.num_heads), int(mod.num_kv_heads),
                max_seq, base, rope if isinstance(rope, RotaryEmbedding) else None,
            )
    raise ValueError("Cannot infer attention dimensions: model contains no GQA/SWA module.")


def _infer_device_and_dtype(model: nn.Module) -> tuple[torch.device, torch.dtype]:
    """Return first parameter's device and floating dtype, defaulting to CPU fp32."""
    for param in model.parameters():
        return param.device, param.dtype if param.is_floating_point() else torch.float32
    return torch.device("cpu"), torch.float32


def _build_mtp_head(model: GraphModule, mtp_cfg: DeepSeekMtpConfig) -> DeepSeekMtpHead:
    """Instantiate ``DeepSeekMtpHead`` matching ``model`` dimensions, device, dtype, and RoPE."""
    model_dim, num_heads, num_kv_heads, max_seq, rope_base, rope = _infer_attn_spec(model)
    dev, dtype = _infer_device_and_dtype(model)
    with torch.device(dev):
        head = DeepSeekMtpHead(
            model_dim=model_dim, num_heads=num_heads, num_kv_heads=num_kv_heads,
            ffn_hidden_dim=mtp_cfg.resolved_ffn_hidden_dim(),
            num_offsets=mtp_cfg.resolved_num_offsets(),
            num_layers_per_stage=mtp_cfg.resolved_num_layers_per_stage(),
            share_weights=mtp_cfg.is_shared_weights(),
            loop_counts=mtp_cfg.resolved_loop_counts(),
            use_qk_norm=mtp_cfg.use_qk_norm, use_rope=(rope is not None),
            max_seq_len=max_seq, rope_base=rope_base, norm_eps=mtp_cfg.norm_eps,
            dropout=mtp_cfg.dropout, use_bias=mtp_cfg.use_bias,
            use_fused_projections=mtp_cfg.use_fused_projections, rope=rope,
            use_gradient_checkpointing=model.use_gradient_checkpointing,
            use_elr=mtp_cfg.uses_elr(), d_cond=mtp_cfg.d_cond,
            low_rank=mtp_cfg.low_rank, entry_shift=mtp_cfg.entry_shift,
            loop1_scale=mtp_cfg.loop1_scale,
            offset_dim=mtp_cfg.resolved_offset_dim(),
            offset_emb_dim=mtp_cfg.offset_emb_dim,
            use_moe=mtp_cfg.uses_moe(),
            num_routed_experts=mtp_cfg.resolved_num_routed_experts(),
            num_shared_experts=mtp_cfg.resolved_num_shared_experts(),
            top_k=mtp_cfg.resolved_top_k(),
            expert_hidden_dim=mtp_cfg.resolved_expert_hidden_dim(),
        )
    if dev.type != "meta":
        head = head.to(device=dev, dtype=dtype)
    if rope is not None:
        head.set_rope(rope)
    return head


def _wire_mtp_node(model: GraphModule, head: DeepSeekMtpHead) -> None:
    """Register ``head`` before ``lm_head`` on copied graph metadata and attach port hooks."""
    model.add_module("deepseek_mtp", head)
    # Copy graph dicts/lists so attaching never mutates a caller-shared spec dictionary.
    model.exec_order = list(model.exec_order)
    model.nodes_cfg = dict(model.nodes_cfg)
    model.outputs_cfg = dict(model.outputs_cfg)
    model.exec_order.insert(model.exec_order.index("lm_head"), "deepseek_mtp")
    node_cfg: dict[str, Any] = {
        "type": "deepseek_mtp_head",
        "inputs": {"hidden_states": "final_norm.tokens", "token_embeddings": "embed.tokens"},
    }
    model.nodes_cfg["deepseek_mtp"] = node_cfg
    model.outputs_cfg["mtp_hidden_states"] = {
        "from": "deepseek_mtp.mtp_hidden_states", "shape": ["B", "T", "D"], "dtype": "floating",
    }
    model.output_ports = (*model.output_ports, PortSpec("mtp_hidden_states", ("B", "T", "D"), "floating"))  # noqa: E501
    if model._port_hook_handles:
        handles = PortValidator.attach_hooks(
            head, head.input_ports, head.output_ports, f"{model.node_path}.deepseek_mtp"
        )
        model._port_hook_handles.extend(handles)


class DeepSeekMtpAttacher:
    """Safely attaches an opt-in ``DeepSeekMtpHead`` directly before ``lm_head`` on a trunk."""

    @staticmethod
    def attach(model: nn.Module, mtp_cfg: DeepSeekMtpConfig) -> nn.Module:
        """Attach ``DeepSeekMtpHead`` to ``model`` according to ``mtp_cfg`` and return it."""
        if hasattr(model, "deepseek_mtp"):
            return model
        if not isinstance(model, GraphModule):
            raise ValueError(
                f"DeepSeekMtpAttacher requires a GraphModule trunk, got {type(model).__name__}."
            )
        required = {"embed", "final_norm", "lm_head"}
        missing = sorted(required - set(model.exec_order))
        if missing or not model.exec_order or model.exec_order[-1] != "lm_head":
            raise ValueError(
                "Trunk must define 'embed', 'final_norm', and end with 'lm_head' in exec_order; "
                f"missing={missing}, exec_order={model.exec_order}."
            )
        head = _build_mtp_head(model, mtp_cfg)
        _wire_mtp_node(model, head)
        return model
