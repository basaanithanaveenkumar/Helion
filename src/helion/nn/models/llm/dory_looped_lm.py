"""Dory 2.0 / ELR looped causal language model with AdaLN conditioning and delta updates."""

from typing import Any

import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from helion.core.registry import MODELS
from helion.nn.blocks.decoder.decoder_block import DecoderBlock
from helion.nn.blocks.heads.causal_lm_head import CausalLmHead
from helion.nn.blocks.looping.dory_decoder_block import DoryDecoderBlock
from helion.nn.blocks.moe.deepseek_moe import DeepSeekMoE
from helion.nn.layers.embedding.token_embedding import TokenEmbedding
from helion.nn.layers.looping.adaptive_delta_update import AdaptiveDeltaUpdate
from helion.nn.layers.looping.entry_modulation import EntryModulation
from helion.nn.layers.looping.loop_conditioner import LoopConditioner
from helion.nn.layers.positional.rotary_embedding import RotaryEmbedding


@MODELS.register("dory_looped_lm")
class DoryLoopedLM(nn.Module):
    """Dory 2.0 looped Transformer: prelude -> conditioned core x k -> conditioned coda."""

    def __init__(
        self, vocab_size: int, model_dim: int, num_heads: int, num_kv_heads: int,
        ffn_hidden_dim: int, num_prelude_layers: int = 3, num_core_layers: int = 10,
        num_coda_layers: int = 3, num_loops: int = 2, max_loops: int = 4,
        d_cond: int = 128, low_rank: int = 16, prelude_use_moe: bool = False,
        core_use_moe: bool = True, coda_use_moe: bool = False,
        num_routed_experts: int = 16, num_shared_experts: int = 1, top_k: int = 2,
        expert_hidden_dim: int = 1024, max_seq_len: int = 4096,
        rope_base: float = 10000.0, use_qk_norm: bool = True, dropout: float = 0.0,
        tie_embeddings: bool = True, use_bias: bool = False,
        use_gradient_checkpointing: bool = False, checkpoint_every_n_layers: int = 1,
        truncated_bptt_steps: int | None = None,
    ) -> None:
        """Build embedding, prelude, Dory conditioning modules, shared core, coda, and LM head."""
        super().__init__()
        self._validate_args(
            num_prelude_layers, num_core_layers, num_coda_layers,
            num_loops, max_loops, truncated_bptt_steps,
        )
        self.vocab_size, self.model_dim = vocab_size, model_dim
        self.num_loops, self.max_loops = num_loops, max_loops
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.checkpoint_every_n_layers = checkpoint_every_n_layers
        self.truncated_bptt_steps = truncated_bptt_steps
        init_kw = {k: v for k, v in locals().items() if k not in ("self", "__class__")}
        self._init_modules(**init_kw)

    def _validate_args(
        self, n_pre: int, n_core: int, n_coda: int,
        num_loops: int, max_loops: int, tbptt: int | None,
    ) -> None:
        if min(n_pre, n_core, n_coda) < 0:
            raise ValueError("Layer counts must be non-negative.")
        if max_loops < 1 or not (1 <= num_loops <= max_loops):
            raise ValueError(
                f"Expected 1 <= num_loops <= max_loops, got {num_loops} / {max_loops}."
            )
        if tbptt is not None and tbptt < 1:
            raise ValueError(f"truncated_bptt_steps must be >= 1 or None, got {tbptt}.")

    def _init_modules(self, **kw: Any) -> None:
        head_dim = kw["model_dim"] // kw["num_heads"]
        self.rope = RotaryEmbedding(head_dim, kw["max_seq_len"], kw["rope_base"])
        blk_kw: dict[str, Any] = dict(
            model_dim=kw["model_dim"], num_heads=kw["num_heads"], num_kv_heads=kw["num_kv_heads"],
            ffn_hidden_dim=kw["ffn_hidden_dim"], num_routed_experts=kw["num_routed_experts"],
            num_shared_experts=kw["num_shared_experts"], top_k=kw["top_k"],
            expert_hidden_dim=kw["expert_hidden_dim"], use_qk_norm=kw["use_qk_norm"],
            use_rope=True, max_seq_len=kw["max_seq_len"], rope_base=kw["rope_base"],
            dropout=kw["dropout"], use_bias=kw["use_bias"], rope=self.rope,
        )
        self.embedding = TokenEmbedding(kw["vocab_size"], kw["model_dim"])
        self.loop_conditioner = LoopConditioner(d_cond=kw["d_cond"], max_loops=kw["max_loops"])
        self.entry_modulation = EntryModulation(model_dim=kw["model_dim"], d_cond=kw["d_cond"])
        self.adaptive_delta = AdaptiveDeltaUpdate(model_dim=kw["model_dim"], d_cond=kw["d_cond"])
        self.input_block = nn.ModuleList([
            DecoderBlock(use_moe=kw["prelude_use_moe"], **blk_kw)
            for _ in range(kw["num_prelude_layers"])
        ])
        self.shared_block = self._build_conditioned(
            kw["num_core_layers"], kw["core_use_moe"], kw["d_cond"], kw["low_rank"], blk_kw
        )
        self.output_block = self._build_conditioned(
            kw["num_coda_layers"], kw["coda_use_moe"], kw["d_cond"], kw["low_rank"], blk_kw
        )
        tie_w = self.embedding.weight if kw["tie_embeddings"] else None
        self.lm_head = CausalLmHead(kw["model_dim"], kw["vocab_size"], tie_weight=tie_w)

    def _build_conditioned(
        self, n_layers: int, use_moe: bool, d_cond: int, low_rank: int, blk_kw: dict[str, Any],
    ) -> nn.ModuleList:
        return nn.ModuleList([
            DoryDecoderBlock(use_moe=use_moe, d_cond=d_cond, low_rank=low_rank, **blk_kw)
            for _ in range(n_layers)
        ])

    def update_router_biases(self, expert_loads: list[Tensor], rate: float) -> None:
        """Update auxiliary-loss-free router biases across prelude, core, and coda MoE layers."""
        blocks: list[nn.Module] = [*self.input_block, *self.shared_block, *self.output_block]
        moe_layers = [
            b.ffn for b in blocks
            if isinstance(b, (DecoderBlock, DoryDecoderBlock)) and isinstance(b.ffn, DeepSeekMoE)
        ]
        for moe_ffn, load in zip(moe_layers, expert_loads, strict=True):
            moe_ffn.update_router_bias(load, rate)

    def _run_layer(
        self, layer: nn.Module, hidden: Tensor, mask: Tensor | None,
        cond: Tensor | None, idx: int,
    ) -> dict[str, Any]:
        use_ckpt = (
            self.use_gradient_checkpointing and self.training
            and torch.is_grad_enabled() and idx % self.checkpoint_every_n_layers == 0
        )
        if cond is None:
            if use_ckpt:
                return checkpoint(
                    lambda h, m, b=layer: b(h, attention_mask=m), hidden, mask, use_reentrant=False
                )
            return layer(hidden, attention_mask=mask)
        if use_ckpt:
            return checkpoint(
                lambda h, c, m, b=layer: b(h, cond=c, attention_mask=m),
                hidden, cond, mask, use_reentrant=False,
            )
        return layer(hidden, cond=cond, attention_mask=mask)

    def _run_stack(
        self, blocks: nn.ModuleList, hidden: Tensor, mask: Tensor | None, cond: Tensor | None
    ) -> tuple[Tensor, Tensor, dict[str, Any]]:
        attn_maxes, act_rms, act_ratio, loads = [], [], [], []
        moe_aux, last_w = hidden.new_zeros(()), hidden.new_zeros(())
        for idx, layer in enumerate(blocks):
            out = self._run_layer(layer, hidden, mask, cond, idx)
            hidden = out["output"]  # (B, T, D)
            for key, bucket in (
                ("attention_logit_max", attn_maxes), ("act_rms", act_rms),
                ("act_max_over_rms", act_ratio),
            ):
                if key in out:
                    bucket.append(out[key])
            last_w = out.get("weights", last_w)  # (B, H, T, T)
            if out.get("expert_load") is not None:
                loads.append(out["expert_load"])
                moe_aux = moe_aux + out["seq_aux_loss"]  # ()
        return hidden, moe_aux, {
            "attention_logit_max": attn_maxes, "act_rms": act_rms,
            "act_max_over_rms": act_ratio, "expert_load": loads,
            "last_attention_weights": last_w,
        }

    def _step_loop(
        self, state: Tensor, h_in: Tensor, mask: Tensor | None,
        c_i: Tensor, loop_idx: int, is_detached: bool,
    ) -> tuple[Tensor, Tensor, dict[str, Any]]:
        s_tilde = state + h_in  # (B, T, D)
        if is_detached:
            with torch.no_grad():
                z_i = self.entry_modulation(s_tilde, h_in, c_i, loop_idx=loop_idx)  # (B, T, D)
                r_i, aux_i, diag_i = self._run_stack(self.shared_block, z_i, mask, c_i)
                next_state = self.adaptive_delta(
                    state, r_i, s_tilde, c_i, loop_idx=loop_idx
                ).detach()  # (B, T, D)
            return next_state, aux_i, diag_i
        z_i = self.entry_modulation(s_tilde, h_in, c_i, loop_idx=loop_idx)  # (B, T, D)
        r_i, aux_i, diag_i = self._run_stack(self.shared_block, z_i, mask, c_i)
        next_state = self.adaptive_delta(state, r_i, s_tilde, c_i, loop_idx=loop_idx)  # (B, T, D)
        return next_state, aux_i, diag_i

    def _run_loops(
        self, h_in: Tensor, mask: Tensor | None, k: int
    ) -> tuple[Tensor, Tensor, Tensor, dict[str, Any]]:
        state = h_in  # (B, T, D)
        total_aux = h_in.new_zeros(())  # ()
        c_last = self.loop_conditioner(k, k, self.max_loops)  # (1, 1, C)
        merged: dict[str, Any] = {
            "attention_logit_max": [], "act_rms": [], "act_max_over_rms": [],
            "expert_load": [], "last_attention_weights": h_in.new_zeros(()),
            "loop_act_rms": [], "loop_state_delta_norm": [],
        }
        per_loop_loads: list[list[Tensor]] = []
        tbptt = self.truncated_bptt_steps
        for loop_idx in range(1, k + 1):
            is_detached = self.training and tbptt is not None and loop_idx <= k - tbptt
            c_i = self.loop_conditioner(loop_idx, k, self.max_loops)  # (1, 1, C)
            if loop_idx == k:
                c_last = c_i  # (1, 1, C)
            prev_state = state  # (B, T, D)
            state, aux_i, diag_i = self._step_loop(state, h_in, mask, c_i, loop_idx, is_detached)
            s_fp32, p_fp32 = state.detach().float(), prev_state.detach().float()
            merged["loop_act_rms"].append(torch.sqrt(s_fp32.pow(2).mean()))  # ()
            denom = p_fp32.norm().clamp_min(1e-8)  # ()
            merged["loop_state_delta_norm"].append((s_fp32 - p_fp32).norm() / denom)  # ()
            total_aux = total_aux + aux_i  # ()
            for key in ("attention_logit_max", "act_rms", "act_max_over_rms"):
                merged[key].extend(diag_i[key])
            if diag_i["expert_load"]:
                per_loop_loads.append(diag_i["expert_load"])
            merged["last_attention_weights"] = diag_i["last_attention_weights"]
        if per_loop_loads:
            merged["expert_load"] = [
                torch.stack([ld[i].detach().float() for ld in per_loop_loads]).mean(dim=0)
                for i in range(len(per_loop_loads[0]))
            ]
        return state, c_last, total_aux, merged

    def forward(
        self, input_ids: Tensor, attention_mask: Tensor | None = None, num_loops: int | None = None,
    ) -> dict[str, Any]:
        """Run Dory 2.0 looped forward pass and return logits, aux losses, and diagnostics."""
        k = self.num_loops if num_loops is None else num_loops
        if not (1 <= k <= self.max_loops):
            raise ValueError(f"Expected 1 <= num_loops <= {self.max_loops}, got {k}.")
        # Step 1: embed tokens and run unconditioned prelude stack.
        embedded = self.embedding(input_ids)  # (B, T, D)
        h_in, pre_aux, pre_d = self._run_stack(
            self.input_block, embedded, attention_mask, None
        )  # (B, T, D)
        # Step 2: run recurrent conditioned shared core with adaptive delta updates.
        state, c_last, loop_aux, loop_d = self._run_loops(h_in, attention_mask, k)  # (B, T, D)
        # Step 3: run coda conditioned on final loop vector c_k and project to logits.
        hidden, coda_aux, coda_d = self._run_stack(
            self.output_block, state, attention_mask, c_last
        )  # (B, T, D)
        logits = self.lm_head(hidden)  # (B, T, V)
        diagnostics: dict[str, Any] = {
            key: pre_d[key] + loop_d[key] + coda_d[key]
            for key in ("attention_logit_max", "act_rms", "act_max_over_rms", "expert_load")
        }
        diagnostics["last_attention_weights"] = (
            coda_d["last_attention_weights"] if len(self.output_block) > 0
            else loop_d["last_attention_weights"]
        )
        diagnostics["loop_act_rms"] = loop_d["loop_act_rms"]
        diagnostics["loop_state_delta_norm"] = loop_d["loop_state_delta_norm"]
        diagnostics["expected_loop_depth"] = h_in.new_tensor(float(k))  # ()
        return {
            "logits": logits, "aux_losses": {"moe_balance": pre_aux + loop_aux + coda_aux},
            "diagnostics": diagnostics,
        }
