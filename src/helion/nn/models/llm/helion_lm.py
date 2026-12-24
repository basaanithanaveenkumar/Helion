"""Helion causal language model with Pre-RMSNorm, QK-Norm, GQA, DeepSeekMoE, and LM/MTP heads."""

from typing import Any

import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from helion.core.registry import MODELS
from helion.nn.blocks.decoder.decoder_block import DecoderBlock
from helion.nn.blocks.heads.causal_lm_head import CausalLmHead
from helion.nn.blocks.heads.mtp_head import MtpHead
from helion.nn.blocks.moe.deepseek_moe import DeepSeekMoE
from helion.nn.layers.embedding.token_embedding import TokenEmbedding
from helion.nn.layers.positional.rotary_embedding import RotaryEmbedding
from helion.nn.layers.positional.sinusoidal_encoding import SinusoidalEncoding


@MODELS.register("helion_lm")
class HelionLM(nn.Module):
    """Complete causal LLM supporting RoPE (default) or sinusoidal PE, DeepSeekMoE, and MTP."""

    def __init__(
        self,
        vocab_size: int, model_dim: int, num_layers: int, num_heads: int,
        num_kv_heads: int, ffn_hidden_dim: int, first_k_dense_layers: int = 1,
        num_routed_experts: int = 16, num_shared_experts: int = 1, top_k: int = 2,
        expert_hidden_dim: int | None = None, max_seq_len: int = 2048,
        positional_encoding: str = "rope", rope_base: float = 10000.0,
        use_qk_norm: bool = True, use_mtp_head: bool = False, mtp_num_offsets: int = 4,
        logit_softcap: float | None = None, dropout: float = 0.0,
        tie_embeddings: bool = False, use_bias: bool = False,
        use_gradient_checkpointing: bool = False, checkpoint_every_n_layers: int = 1,
    ) -> None:
        """Build token embedding, optional sinusoidal PE, decoder stack, and LM/MTP heads."""
        super().__init__()
        self._validate_args(num_layers, positional_encoding)
        if checkpoint_every_n_layers < 1:
            raise ValueError(f"checkpoint_every_n_layers must be >= 1, got {checkpoint_every_n_layers}.")  # noqa: E501
        self.vocab_size, self.model_dim = vocab_size, model_dim
        self.positional_encoding, self.use_mtp_head = positional_encoding, use_mtp_head
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.checkpoint_every_n_layers = checkpoint_every_n_layers
        self.embedding = TokenEmbedding(vocab_size, model_dim)
        self.sinusoidal_pe = self._build_pe(positional_encoding, model_dim, max_seq_len, rope_base)
        self.rope: RotaryEmbedding | None = (RotaryEmbedding(model_dim // num_heads, max_seq_len,
                                             rope_base) if positional_encoding == "rope" else None)
        self.layers = self._build_layers(
            num_layers, first_k_dense_layers, model_dim=model_dim, num_heads=num_heads,
            num_kv_heads=num_kv_heads, ffn_hidden_dim=ffn_hidden_dim,
            num_routed_experts=num_routed_experts, num_shared_experts=num_shared_experts,
            top_k=top_k, expert_hidden_dim=expert_hidden_dim, use_qk_norm=use_qk_norm,
            use_rope=(positional_encoding == "rope"), max_seq_len=max_seq_len, rope_base=rope_base,
            logit_softcap=logit_softcap, dropout=dropout, use_bias=use_bias, rope=self.rope,
        )
        tie_w = self.embedding.weight if tie_embeddings else None
        self.lm_head = CausalLmHead(model_dim, vocab_size, tie_weight=tie_w)
        self.mtp_head: MtpHead | None = (
            MtpHead(model_dim, vocab_size, num_offsets=mtp_num_offsets) if use_mtp_head else None
        )

    def _validate_args(self, num_layers: int, positional_encoding: str) -> None:
        """Validate layer count and positional encoding mode."""
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}.")
        if positional_encoding not in ("rope", "sinusoidal"):
            raise ValueError(
                f"positional_encoding must be 'rope' or 'sinusoidal', got {positional_encoding!r}."
            )

    def _build_pe(
        self, mode: str, model_dim: int, max_seq_len: int, rope_base: float
    ) -> SinusoidalEncoding | None:
        """Return sinusoidal PE module when requested, otherwise None (RoPE in attention)."""
        if mode == "sinusoidal":
            return SinusoidalEncoding(model_dim, max_seq_len=max_seq_len, base=rope_base)
        return None

    def _build_layers(
        self, num_layers: int, first_k_dense_layers: int, **kwargs: Any
    ) -> nn.ModuleList:
        """Instantiate stacked Pre-RMSNorm decoder blocks (dense first-k, then MoE)."""
        blocks = [
            DecoderBlock(use_moe=(idx >= first_k_dense_layers), **kwargs)
            for idx in range(num_layers)
        ]
        return nn.ModuleList(blocks)

    def update_router_biases(self, expert_loads: list[Tensor], rate: float) -> None:
        """Update auxiliary-loss-free router biases across all MoE decoder layers."""
        moe_layers = [
            block.ffn for block in self.layers if isinstance(block.ffn, DeepSeekMoE)
        ]
        for moe_ffn, load in zip(moe_layers, expert_loads, strict=True):
            moe_ffn.update_router_bias(load, rate)

    def _call_block(
        self, idx: int, block: nn.Module, hidden: Tensor, mask: Tensor | None
    ) -> dict[str, Any]:
        """Run one decoder block, optionally under non-reentrant activation checkpointing."""
        use_ckpt = (
            self.use_gradient_checkpointing and self.training
            and torch.is_grad_enabled() and idx % self.checkpoint_every_n_layers == 0
        )
        if use_ckpt:
            res: dict[str, Any] = checkpoint(
                lambda h, m, b=block: b(h, attention_mask=m), hidden, mask, use_reentrant=False
            )
            return res
        out: dict[str, Any] = block(hidden, attention_mask=mask)
        return out

    def _run_blocks(
        self, hidden: Tensor, attention_mask: Tensor | None
    ) -> tuple[Tensor, Tensor, dict[str, Any]]:
        """Run all decoder blocks and collect per-layer diagnostic tensors."""
        attn_maxes, act_rms, act_ratio, expert_loads = [], [], [], []
        moe_aux, last_weights = hidden.new_zeros(()), hidden.new_zeros(())
        for idx, block in enumerate(self.layers):
            blk = self._call_block(idx, block, hidden, attention_mask)
            hidden = blk["output"]  # (B, T, D)
            attn_maxes.append(blk["attention_logit_max"])
            act_rms.append(blk["act_rms"])
            act_ratio.append(blk["act_max_over_rms"])
            last_weights = blk["weights"]  # (B, H, T, T)
            if blk["expert_load"] is not None:
                expert_loads.append(blk["expert_load"])
                moe_aux = moe_aux + blk["seq_aux_loss"]  # ()
        return hidden, moe_aux, {
            "attention_logit_max": attn_maxes, "act_rms": act_rms,
            "act_max_over_rms": act_ratio, "expert_load": expert_loads,
            "last_attention_weights": last_weights,
        }

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
    ) -> dict[str, Any]:
        """Return ``logits``, optional ``mtp_logits``, ``aux_losses``, and ``diagnostics``."""
        # Step 1: embed input token IDs and optionally add sinusoidal PE.
        hidden = self.embedding(input_ids)  # (B, T, D)
        if self.sinusoidal_pe is not None:
            hidden = self.sinusoidal_pe(hidden)  # (B, T, D)
        # Step 2: run stacked Pre-RMSNorm decoder blocks and gather diagnostics.
        hidden, moe_aux, diagnostics = self._run_blocks(hidden, attention_mask)  # (B, T, D)
        # Step 3: compute causal LM logits and optional MTP head logits.
        logits = self.lm_head(hidden)  # (B, T, V)
        mtp_logits = self.mtp_head(hidden) if self.mtp_head is not None else None
        return {
            "logits": logits,
            "mtp_logits": mtp_logits,
            "aux_losses": {"moe_balance": moe_aux},
            "diagnostics": diagnostics,
        }
