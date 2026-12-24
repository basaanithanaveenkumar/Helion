"""Shared-weight recurrent core block with L2 norm, injection, TBPTT, and optional halting."""

from contextlib import nullcontext
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from helion.core.ports.port_spec import PortSpec
from helion.core.registry import BLOCKS
from helion.nn.blocks.decoder.decoder_block import DecoderBlock
from helion.nn.layers.looping.halting_gate import HaltingGate
from helion.nn.layers.looping.input_injection import InputInjection
from helion.nn.layers.looping.loop_step_embedding import LoopStepEmbedding
from helion.nn.layers.normalization.l2_norm import L2Norm
from helion.nn.layers.positional.rotary_embedding import RotaryEmbedding


@BLOCKS.register("looped_core")
class LoopedCore(nn.Module):
    """Repeats a shared stack of ``DecoderBlock`` layers with input injection and L2 norms."""

    input_ports = (
        PortSpec("tokens", ("B", "T", "D"), "floating"),
        PortSpec("attention_mask", ("...", "T"), "bool", optional=True),
    )
    output_ports = (
        PortSpec("output", ("B", "T", "D"), "floating"),
        PortSpec("halting_probs", ("B", "T", "K"), "floating", optional=True),
        PortSpec("expected_loops", (), "floating"), PortSpec("moe_aux_loss", (), "floating"),
    )

    def __init__(
        self, model_dim: int, num_heads: int, num_kv_heads: int, ffn_hidden_dim: int,
        num_core_layers: int = 4, num_loops: int = 8, injection_mode: str = "add",
        use_loop_l2_norm: bool = True, use_loop_step_embedding: bool = True,
        truncated_bptt_steps: int | None = 4, use_adaptive_halting: bool = False,
        halting_bias_init: float = -2.0, use_moe: bool = True, num_routed_experts: int = 16,
        num_shared_experts: int = 1, top_k: int = 2, expert_hidden_dim: int | None = None,
        use_qk_norm: bool = True, use_rope: bool = True, max_seq_len: int = 2048,
        rope_base: float = 10000.0, logit_softcap: float | None = None, dropout: float = 0.0,
        use_bias: bool = False, use_gradient_checkpointing: bool = False,
        checkpoint_every_n_layers: int = 1, rope: RotaryEmbedding | None = None,
    ) -> None:
        """Build shared decoder stack, injection, L2 norms, step embedding, and halting gate."""
        super().__init__()
        self._validate_args(num_core_layers, num_loops, truncated_bptt_steps,
                            checkpoint_every_n_layers)
        self.num_loops, self.truncated_bptt_steps = num_loops, truncated_bptt_steps
        self.use_adaptive_halting = use_adaptive_halting
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.checkpoint_every_n_layers = checkpoint_every_n_layers
        self.input_injection = InputInjection(model_dim, mode=injection_mode, use_bias=use_bias)
        self.pre_loop_norm: L2Norm | None = L2Norm() if use_loop_l2_norm else None
        self.post_loop_norm: L2Norm | None = L2Norm() if use_loop_l2_norm else None
        self.loop_step_embedding = LoopStepEmbedding(num_loops, model_dim) if use_loop_step_embedding else None  # noqa: E501
        self.halting_gate = HaltingGate(model_dim, halting_bias_init) if use_adaptive_halting else None  # noqa: E501
        self.last_diagnostics: dict[str, Any] = {}
        self.rope: RotaryEmbedding | None = (
            rope if (rope is not None or not use_rope)
            else RotaryEmbedding(model_dim // num_heads, max_seq_len=max_seq_len, base=rope_base)
        )
        self.core_layers = self._build_core_layers(
            num_core_layers, model_dim=model_dim, num_heads=num_heads, num_kv_heads=num_kv_heads,
            ffn_hidden_dim=ffn_hidden_dim, use_moe=use_moe, num_routed_experts=num_routed_experts,
            num_shared_experts=num_shared_experts, top_k=top_k, expert_hidden_dim=expert_hidden_dim,
            use_qk_norm=use_qk_norm, use_rope=use_rope, max_seq_len=max_seq_len,
            rope_base=rope_base, logit_softcap=logit_softcap, dropout=dropout, use_bias=use_bias,
            rope=self.rope,
        )

    def _build_core_layers(self, n_layers: int, **kw: Any) -> nn.ModuleList:
        return nn.ModuleList([DecoderBlock(**kw) for _ in range(n_layers)])

    def _validate_args(self, n_layers: int, n_loops: int, tbptt: int | None, ckpt_n: int) -> None:
        if n_layers < 1 or n_loops < 1 or ckpt_n < 1:
            msg = f"Expected positive layers/loops/ckpt_n, got {n_layers}, {n_loops}, {ckpt_n}."
            raise ValueError(msg)
        if tbptt is not None and tbptt < 1:
            raise ValueError(f"truncated_bptt_steps must be >= 1 or None, got {tbptt}.")

    def _call_block(self, idx: int, blk: nn.Module, x: Tensor, m: Tensor | None) -> dict[str, Any]:
        ckpt_on = (self.use_gradient_checkpointing and self.training
                   and torch.is_grad_enabled() and idx % self.checkpoint_every_n_layers == 0)
        if ckpt_on:
            res: dict[str, Any] = checkpoint(
                lambda h, mask, b=blk: b(h, attention_mask=mask), x, m, use_reentrant=False
            )
            return res
        return dict(blk(x, attention_mask=m))

    def _run_one_loop(
        self, state: Tensor, anchor: Tensor, loop_idx: int, mask: Tensor | None
    ) -> tuple[Tensor, Tensor, dict[str, Any]]:
        # Step 1: inject initial prelude anchor into the recurrent hidden state.
        hidden = self.input_injection(state, anchor)  # (B, T, D)
        # Step 2: add optional learned loop-iteration embedding.
        if self.loop_step_embedding is not None and loop_idx < self.loop_step_embedding.max_loops:
            hidden = self.loop_step_embedding(hidden, loop_idx)  # (B, T, D)
        # Step 3: apply optional pre-recurrent L2 normalization.
        if self.pre_loop_norm is not None:
            hidden = self.pre_loop_norm(hidden)  # (B, T, D)
        # Step 4: pass through the shared stack of decoder blocks.
        attn_maxes, act_rms, act_ratio, loads = [], [], [], []
        moe_aux, last_w = hidden.new_zeros(()), hidden.new_zeros(())
        for idx, block in enumerate(self.core_layers):
            blk = self._call_block(idx, block, hidden, mask)
            hidden = blk["output"]  # (B, T, D)
            attn_maxes.append(blk["attention_logit_max"])
            act_rms.append(blk["act_rms"])
            act_ratio.append(blk["act_max_over_rms"])
            last_w = blk["weights"]  # (B, H, T, T)
            if blk["expert_load"] is not None:
                loads.append(blk["expert_load"])
                moe_aux = moe_aux + blk["seq_aux_loss"]  # ()
        # Step 5: apply optional post-recurrent L2 normalization.
        if self.post_loop_norm is not None:
            hidden = self.post_loop_norm(hidden)  # (B, T, D)
        return hidden, moe_aux, {
            "attention_logit_max": attn_maxes, "act_rms": act_rms,
            "act_max_over_rms": act_ratio, "expert_load": loads,
            "last_attention_weights": last_w,
        }

    def _aggregate_loads(self, per_loop_loads: list[list[Tensor]]) -> list[Tensor]:
        non_empty = [loads for loads in per_loop_loads if loads]
        if not non_empty:
            return []
        return [torch.stack([ld[i].float() for ld in non_empty]).mean(dim=0)
                for i in range(len(non_empty[0]))]

    def _halting_step(
        self, state: Tensor, remaining: Tensor, is_last: bool
    ) -> tuple[Tensor, Tensor]:
        assert self.halting_gate is not None
        lam = self.halting_gate(state).to(remaining.dtype)  # (B, T, 1)
        if is_last:
            return remaining + 0.0 * lam, remaining.new_zeros(remaining.shape)  # (B, T, 1)
        return remaining * lam, remaining * (1.0 - lam)  # (B, T, 1)

    def _finalize_halting(
        self, tokens: Tensor, state: Tensor, expected_state: Tensor,
        probs: list[Tensor], total: int,
    ) -> tuple[Tensor, Tensor | None, Tensor]:
        if not probs:
            return state, None, tokens.new_tensor(float(total))  # (B, T, D), None, ()
        halt_t = torch.cat(probs, dim=-1)  # (B, T, K)
        steps = torch.arange(1, total + 1, device=tokens.device, dtype=halt_t.dtype)  # (K,)
        return expected_state, halt_t, (halt_t * steps).sum(dim=-1).mean()  # (B,T,D),(B,T,K),()

    def _run_loop_step(
        self, state: Tensor, anchor: Tensor, loop_idx: int, total: int,
        mask: Tensor | None, is_detached: bool, remaining: Tensor,
    ) -> tuple[Tensor, Tensor, dict[str, Any], Tensor | None, Tensor]:
        state = state.detach() if is_detached else state  # (B, T, D) TBPTT boundary
        with (torch.no_grad() if is_detached else nullcontext()):
            state, step_aux, stats = self._run_one_loop(state, anchor, loop_idx, mask)
            p_k: Tensor | None = None
            if self.halting_gate is not None:
                p_k, remaining = self._halting_step(state, remaining, loop_idx == total - 1)
        return state, step_aux, stats, p_k, remaining

    def forward(
        self, tokens: Tensor, attention_mask: Tensor | None = None, num_loops: int | None = None
    ) -> dict[str, Any]:
        """Run ``num_loops`` recurrent iterations over ``tokens`` of shape ``(B, T, D)``."""
        # Step 1: resolve loop horizon and truncated-BPTT gradient boundary.
        total = self.num_loops if num_loops is None else num_loops
        if total < 1:
            raise ValueError(f"num_loops must be >= 1, got {total}.")
        grad_start = (
            max(0, total - self.truncated_bptt_steps)
            if (self.training and self.truncated_bptt_steps is not None) else 0
        )
        # Step 2: iterate the shared core with optional detach and halting gate.
        state, remaining = tokens, tokens.new_ones((*tokens.shape[:2], 1))  # (B, T, D), (B, T, 1)
        expected_state = tokens.new_zeros(tokens.shape)  # (B, T, D)
        probs, loads, moe_aux = [], [], tokens.new_zeros(())
        last_stats: dict[str, Any] = {}
        for idx in range(total):
            state, step_aux, last_stats, p_k, remaining = self._run_loop_step(
                state, tokens, idx, total, attention_mask, self.training and idx < grad_start,
                remaining,
            )  # (B, T, D), (), dict, (B, T, 1)|None, (B, T, 1)
            moe_aux = moe_aux + step_aux  # ()
            loads.append(last_stats["expert_load"])
            if p_k is not None:
                probs.append(p_k)
                expected_state = expected_state + p_k * state  # (B, T, D)
        # Step 3: record diagnostics on self and return only declared output_ports.
        last_stats["expert_load"] = self._aggregate_loads(loads)
        self.last_diagnostics = last_stats
        final_out, halt_t, exp_loops = self._finalize_halting(tokens, state, expected_state, probs,
                                                              total)
        return {"output": final_out, "halting_probs": halt_t,
                "expected_loops": exp_loops, "moe_aux_loss": moe_aux}
