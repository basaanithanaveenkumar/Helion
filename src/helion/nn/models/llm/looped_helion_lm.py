"""Looped (recurrent-depth) Helion causal LM: Prelude -> Looped Core x K -> Coda."""

from typing import Any

import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from helion.core.registry import MODELS
from helion.nn.blocks.decoder.decoder_block import DecoderBlock
from helion.nn.blocks.heads.causal_lm_head import CausalLmHead
from helion.nn.blocks.heads.mtp_head import MtpHead
from helion.nn.blocks.looping.looped_core import LoopedCore
from helion.nn.blocks.moe.deepseek_moe import DeepSeekMoE
from helion.nn.layers.embedding.token_embedding import TokenEmbedding
from helion.nn.layers.positional.rotary_embedding import RotaryEmbedding
from helion.nn.layers.positional.sinusoidal_encoding import SinusoidalEncoding


@MODELS.register("looped_helion_lm")
class LoopedHelionLM(nn.Module):
    """Recurrent-depth LLM with default fixed loops and opt-in adaptive halting."""

    def __init__(
        self, vocab_size: int, model_dim: int, num_heads: int, num_kv_heads: int,
        ffn_hidden_dim: int, num_prelude_layers: int = 2, num_core_layers: int = 4,
        num_loops: int = 8, num_coda_layers: int = 2, injection_mode: str = "add",
        use_loop_l2_norm: bool = True, use_loop_step_embedding: bool = True,
        truncated_bptt_steps: int | None = 4, use_adaptive_halting: bool = False,
        halting_bias_init: float = -2.0, prelude_use_moe: bool = False, core_use_moe: bool = True,
        coda_use_moe: bool = True, num_routed_experts: int = 16, num_shared_experts: int = 1,
        top_k: int = 2, expert_hidden_dim: int | None = None, max_seq_len: int = 2048,
        positional_encoding: str = "rope", rope_base: float = 10000.0, use_qk_norm: bool = True,
        use_mtp_head: bool = False, mtp_num_offsets: int = 4, logit_softcap: float | None = None,
        dropout: float = 0.0, tie_embeddings: bool = False, use_bias: bool = False,
        use_gradient_checkpointing: bool = False, checkpoint_every_n_layers: int = 1,
    ) -> None:
        """Build token embedding, prelude, shared looped core, coda, and LM/MTP heads."""
        super().__init__()
        self._validate_args(num_prelude_layers, num_coda_layers, positional_encoding)
        self.vocab_size, self.model_dim = vocab_size, model_dim
        self.positional_encoding, self.use_mtp_head = positional_encoding, use_mtp_head
        self.use_adaptive_halting = use_adaptive_halting
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.checkpoint_every_n_layers = checkpoint_every_n_layers
        init_kw = {k: v for k, v in locals().items() if k not in ("self", "__class__")}
        self._init_modules(**init_kw)

    def _init_modules(self, **kw: Any) -> None:
        blk_kw: dict[str, Any] = dict(
            model_dim=kw["model_dim"], num_heads=kw["num_heads"], num_kv_heads=kw["num_kv_heads"],
            ffn_hidden_dim=kw["ffn_hidden_dim"], num_routed_experts=kw["num_routed_experts"],
            num_shared_experts=kw["num_shared_experts"], top_k=kw["top_k"],
            expert_hidden_dim=kw["expert_hidden_dim"], use_qk_norm=kw["use_qk_norm"],
            use_rope=(kw["positional_encoding"] == "rope"), max_seq_len=kw["max_seq_len"],
            rope_base=kw["rope_base"], logit_softcap=kw["logit_softcap"],
            dropout=kw["dropout"], use_bias=kw["use_bias"],
        )
        self.rope: RotaryEmbedding | None = (
            RotaryEmbedding(kw["model_dim"] // kw["num_heads"], kw["max_seq_len"], kw["rope_base"])
            if kw["positional_encoding"] == "rope" else None
        )
        blk_kw["rope"] = self.rope
        self.embedding = TokenEmbedding(kw["vocab_size"], kw["model_dim"])
        self.sinusoidal_pe: SinusoidalEncoding | None = (
            SinusoidalEncoding(kw["model_dim"], kw["max_seq_len"], kw["rope_base"])
            if kw["positional_encoding"] == "sinusoidal" else None
        )
        self.prelude = nn.ModuleList([DecoderBlock(use_moe=kw["prelude_use_moe"], **blk_kw)
                                      for _ in range(kw["num_prelude_layers"])])
        self.core = LoopedCore(
            num_core_layers=kw["num_core_layers"], num_loops=kw["num_loops"],
            injection_mode=kw["injection_mode"], use_loop_l2_norm=kw["use_loop_l2_norm"],
            use_loop_step_embedding=kw["use_loop_step_embedding"],
            truncated_bptt_steps=kw["truncated_bptt_steps"],
            use_adaptive_halting=kw["use_adaptive_halting"],
            halting_bias_init=kw["halting_bias_init"], use_moe=kw["core_use_moe"],
            use_gradient_checkpointing=kw["use_gradient_checkpointing"],
            checkpoint_every_n_layers=kw["checkpoint_every_n_layers"], **blk_kw,
        )
        self.coda = nn.ModuleList([DecoderBlock(use_moe=kw["coda_use_moe"], **blk_kw)
                                   for _ in range(kw["num_coda_layers"])])
        tie_w = self.embedding.weight if kw["tie_embeddings"] else None
        self.lm_head = CausalLmHead(kw["model_dim"], kw["vocab_size"], tie_weight=tie_w)
        self.mtp_head: MtpHead | None = (MtpHead(kw["model_dim"], kw["vocab_size"],
                                                 num_offsets=kw["mtp_num_offsets"])
                                         if kw["use_mtp_head"] else None)

    def _validate_args(self, n_pre: int, n_coda: int, pos_enc: str) -> None:
        if n_pre < 0:
            raise ValueError(f"num_prelude_layers must be >= 0, got {n_pre}.")
        if n_coda < 0:
            raise ValueError(f"num_coda_layers must be >= 0, got {n_coda}.")
        if pos_enc not in ("rope", "sinusoidal"):
            msg = f"positional_encoding must be 'rope' or 'sinusoidal', got {pos_enc!r}."
            raise ValueError(msg)

    def update_router_biases(self, expert_loads: list[Tensor], rate: float) -> None:
        """Update auxiliary-loss-free router biases across prelude, core, and coda MoE layers."""
        all_blocks = [*self.prelude, *self.core.core_layers, *self.coda]
        moe_layers = [b.ffn for b in all_blocks if isinstance(b.ffn, DeepSeekMoE)]
        for moe_ffn, load in zip(moe_layers, expert_loads, strict=True):
            moe_ffn.update_router_bias(load, rate)

    def _run_stack(
        self, blocks: nn.ModuleList, hidden: Tensor, mask: Tensor | None
    ) -> tuple[Tensor, Tensor, dict[str, Any]]:
        attn_maxes, act_rms, act_ratio, loads = [], [], [], []
        moe_aux, last_w = hidden.new_zeros(()), hidden.new_zeros(())
        for idx, block in enumerate(blocks):
            use_ckpt = (
                self.use_gradient_checkpointing and self.training
                and torch.is_grad_enabled() and idx % self.checkpoint_every_n_layers == 0
            )
            if use_ckpt:
                blk: dict[str, Any] = checkpoint(
                    lambda h, m, b=block: b(h, attention_mask=m), hidden, mask, use_reentrant=False
                )
            else:
                blk = block(hidden, attention_mask=mask)
            hidden = blk["output"]  # (B, T, D)
            attn_maxes.append(blk["attention_logit_max"])
            act_rms.append(blk["act_rms"])
            act_ratio.append(blk["act_max_over_rms"])
            last_w = blk["weights"]  # (B, H, T, T)
            if blk["expert_load"] is not None:
                loads.append(blk["expert_load"])
                moe_aux = moe_aux + blk["seq_aux_loss"]  # ()
        return hidden, moe_aux, {
            "attention_logit_max": attn_maxes, "act_rms": act_rms,
            "act_max_over_rms": act_ratio, "expert_load": loads,
            "last_attention_weights": last_w,
        }

    def _merge_diagnostics(
        self, pre_d: dict[str, Any], core_d: dict[str, Any],
        coda_d: dict[str, Any], exp_loops: Tensor,
    ) -> dict[str, Any]:
        last_w = (
            coda_d["last_attention_weights"] if len(self.coda) > 0
            else core_d["last_attention_weights"]
        )
        return {
            "attention_logit_max": (
                pre_d["attention_logit_max"] + core_d["attention_logit_max"]
                + coda_d["attention_logit_max"]
            ),
            "act_rms": pre_d["act_rms"] + core_d["act_rms"] + coda_d["act_rms"],
            "act_max_over_rms": (
                pre_d["act_max_over_rms"] + core_d["act_max_over_rms"] + coda_d["act_max_over_rms"]
            ),
            "expert_load": pre_d["expert_load"] + core_d["expert_load"] + coda_d["expert_load"],
            "last_attention_weights": last_w,
            "expected_loop_depth": exp_loops,
        }

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        num_loops: int | None = None,
    ) -> dict[str, Any]:
        """Return ``logits``, ``mtp_logits``, ``halting_probs``, ``aux_losses``, ``diagnostics``."""
        self.core.use_gradient_checkpointing = self.use_gradient_checkpointing
        self.core.checkpoint_every_n_layers = self.checkpoint_every_n_layers
        # Step 1: embed token IDs and optionally add sinusoidal positional encoding.
        hidden = self.embedding(input_ids)  # (B, T, D)
        if self.sinusoidal_pe is not None:
            hidden = self.sinusoidal_pe(hidden)  # (B, T, D)
        # Step 2: run non-shared prelude decoder blocks.
        hidden, pre_aux, pre_d = self._run_stack(self.prelude, hidden, attention_mask)  # (B, T, D)
        # Step 3: run shared-weight looped core with input injection and L2 norms.
        core_out = self.core(hidden, attention_mask=attention_mask, num_loops=num_loops)
        # Step 4: run non-shared coda decoder blocks.
        hidden, coda_aux, coda_d = self._run_stack(
            self.coda, core_out["output"], attention_mask
        )  # (B, T, D)
        # Step 5: compute causal LM logits and optional MTP head logits.
        logits = self.lm_head(hidden)  # (B, T, V)
        mtp_logits = self.mtp_head(hidden) if self.mtp_head is not None else None
        diagnostics = self._merge_diagnostics(
            pre_d, self.core.last_diagnostics, coda_d, core_out["expected_loops"]
        )
        return {
            "logits": logits, "mtp_logits": mtp_logits,
            "halting_probs": core_out["halting_probs"],
            "aux_losses": {"moe_balance": pre_aux + core_out["moe_aux_loss"] + coda_aux},
            "diagnostics": diagnostics,
        }
