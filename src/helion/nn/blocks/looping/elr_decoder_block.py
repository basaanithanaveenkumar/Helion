"""ELR decoder block wrapping bare GQA and FFN with per-sublayer conditioning."""

from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import BLOCKS
from helion.nn.blocks.moe.deepseek_moe import DeepSeekMoE
from helion.nn.layers.attention.grouped_query_attention import GroupedQueryAttention
from helion.nn.layers.feedforward.swiglu import SwiGLU
from helion.nn.layers.looping.loop_conditioned_sublayer import LoopConditionedSublayer
from helion.nn.layers.normalization.rms_norm import RMSNorm
from helion.nn.layers.positional.rotary_embedding import RotaryEmbedding


@BLOCKS.register("elr_decoder_block")
class ElrDecoderBlock(nn.Module):
    """Pre-RMSNorm decoder block with two ``LoopConditionedSublayer`` wrappers."""

    input_ports = (
        PortSpec("tokens", ("B", "T", "D"), "floating"),
        PortSpec("cond", (1, 1, "C"), "floating"),
        PortSpec("attention_mask", ("...", "T"), "bool", optional=True),
    )
    output_ports = (
        PortSpec("output", ("B", "T", "D"), "floating"),
        PortSpec("weights", ("B", "H", "T", "T"), "floating"),
        PortSpec("attention_logit_max", (), "floating"),
        PortSpec("act_rms", (), "floating"),
        PortSpec("act_max_over_rms", (), "floating"),
        PortSpec("expert_load", ("E",), "floating", optional=True),
        PortSpec("seq_aux_loss", (), "floating"),
    )

    def __init__(
        self, model_dim: int, num_heads: int, num_kv_heads: int, ffn_hidden_dim: int,
        d_cond: int = 256, low_rank: int = 256, use_moe: bool = False,
        num_routed_experts: int = 16, num_shared_experts: int = 1, top_k: int = 2,
        expert_hidden_dim: int | None = None, use_qk_norm: bool = True,
        use_rope: bool = True, max_seq_len: int = 2048, rope_base: float = 10000.0,
        logit_softcap: float | None = None, dropout: float = 0.0, use_bias: bool = False,
        rope: RotaryEmbedding | None = None, router_scoring: str = "sigmoid",
        router_balancing: str = "bias", router_z_loss_coeff: float = 0.0,
    ) -> None:
        """Initialize norms, bare attention, bare FFN, and separate sublayer conditioners."""
        super().__init__()
        self.use_moe = use_moe
        self.collect_diagnostics = True  # StepRunner disables this on non-logged steps
        self.attn_norm = RMSNorm(model_dim)
        self.attention = GroupedQueryAttention(
            model_dim=model_dim, num_heads=num_heads, num_kv_heads=num_kv_heads,
            dropout=dropout, is_causal=True, use_bias=use_bias, use_qk_norm=use_qk_norm,
            use_rope=use_rope, max_seq_len=max_seq_len, rope_base=rope_base,
            logit_softcap=logit_softcap, rope=rope,
        )
        self.ffn_norm = RMSNorm(model_dim)
        if use_moe:
            exp_dim = expert_hidden_dim if expert_hidden_dim is not None else ffn_hidden_dim
            self.ffn: nn.Module = DeepSeekMoE(
                model_dim=model_dim, expert_hidden_dim=exp_dim,
                num_routed_experts=num_routed_experts, top_k=top_k,
                num_shared_experts=num_shared_experts, use_bias=use_bias, dropout=dropout,
                router_scoring=router_scoring, router_balancing=router_balancing,
                router_z_loss_coeff=router_z_loss_coeff,
            )
        else:
            self.ffn = SwiGLU(
                model_dim=model_dim, hidden_dim=ffn_hidden_dim, use_bias=use_bias, dropout=dropout
            )
        self.attn_cond = LoopConditionedSublayer(model_dim, d_cond=d_cond, rank=low_rank)
        self.ffn_cond = LoopConditionedSublayer(model_dim, d_cond=d_cond, rank=low_rank)

    def forward(
        self,
        tokens: Tensor,
        cond: Tensor,
        attention_mask: Tensor | None = None,
    ) -> dict[str, Any]:
        """Run conditioned attention and FFN sublayers directly on bare operators."""
        attn_stats: dict[str, Tensor] = {}
        moe_stats: dict[str, Tensor | None] = {
            "expert_load": None,
            "seq_aux_loss": tokens.new_zeros(()),
        }

        def attn_fn(h: Tensor) -> Tensor:
            attn_out = self.attention(h, attention_mask=attention_mask)
            attn_stats["weights"] = attn_out["weights"]  # (B, H, T, T)
            attn_stats["attention_logit_max"] = attn_out["attention_logit_max"]  # ()
            return attn_out["output"]  # (B, T, D)

        def ffn_fn(h: Tensor) -> Tensor:
            if isinstance(self.ffn, DeepSeekMoE):
                moe_out = self.ffn(h)
                moe_stats["expert_load"] = moe_out["expert_load"]  # (E,)
                moe_stats["seq_aux_loss"] = moe_out["seq_aux_loss"]  # ()
                return moe_out["output"]  # (B, T, D)
            return self.ffn(h)  # (B, T, D)

        # Step 1: conditioned bare attention sublayer (single residual inside attn_cond).
        hidden = self.attn_cond(tokens, cond, self.attn_norm, attn_fn)  # (B, T, D)
        # Step 2: conditioned bare FFN sublayer (single residual inside ffn_cond).
        output = self.ffn_cond(hidden, cond, self.ffn_norm, ffn_fn)  # (B, T, D)
        # Step 3: compute activation RMS and max/RMS diagnostics.
        if self.collect_diagnostics:
            out_fp32 = output.detach().float()  # (B, T, D)
            mean_sq = out_fp32.pow(2).mean()  # ()
            safe_mean_sq = mean_sq.clamp_min(1e-12)  # ()
            act_rms = torch.sqrt(safe_mean_sq)  # ()
            peak_abs = out_fp32.abs().max()  # ()
            act_max_over_rms = peak_abs / act_rms  # ()
        else:
            # Stats are only read on logged steps; skip two full-tensor fp32 passes otherwise.
            act_rms = output.new_zeros((), dtype=torch.float32)  # ()
            act_max_over_rms = output.new_zeros((), dtype=torch.float32)  # ()
        return {
            "output": output,
            "weights": attn_stats["weights"],
            "attention_logit_max": attn_stats["attention_logit_max"],
            "act_rms": act_rms,
            "act_max_over_rms": act_max_over_rms,
            "expert_load": moe_stats["expert_load"],
            "seq_aux_loss": moe_stats["seq_aux_loss"],
        }
