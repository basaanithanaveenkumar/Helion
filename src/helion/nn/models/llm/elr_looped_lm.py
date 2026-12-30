"""ELR looped causal language model with AdaLN conditioning and delta updates."""

from contextlib import nullcontext
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from helion.core.registry import MODELS
from helion.nn.blocks.decoder.decoder_block import DecoderBlock
from helion.nn.blocks.heads.causal_lm_head import CausalLmHead
from helion.nn.blocks.looping.elr_decoder_block import ElrDecoderBlock
from helion.nn.blocks.moe.deepseek_moe import DeepSeekMoE
from helion.nn.layers.embedding.token_embedding import TokenEmbedding
from helion.nn.layers.looping.adaptive_delta_update import AdaptiveDeltaUpdate
from helion.nn.layers.looping.entry_modulation import EntryModulation
from helion.nn.layers.looping.loop_conditioner import LoopConditioner
from helion.nn.layers.normalization.rms_norm import RMSNorm
from helion.nn.layers.positional.rotary_embedding import RotaryEmbedding

_LAYER_DIAG_KEYS = ("attention_logit_max", "act_rms", "act_max_over_rms")


@MODELS.register("elr_looped_lm")
class ElrLoopedLM(nn.Module):
    """ELR looped Transformer: prelude -> conditioned core x k -> conditioned coda."""

    def __init__(
        self, vocab_size: int, model_dim: int, num_heads: int, num_kv_heads: int,
        ffn_hidden_dim: int, num_prelude_layers: int = 3, num_core_layers: int = 10,
        num_coda_layers: int = 3, num_loops: int = 2, max_loops: int = 4,
        d_cond: int = 128, low_rank: int = 256, prelude_use_moe: bool = False,
        core_use_moe: bool = True, coda_use_moe: bool = False,
        num_routed_experts: int = 16, num_shared_experts: int = 1, top_k: int = 2,
        expert_hidden_dim: int = 1024, max_seq_len: int = 4096,
        rope_base: float = 10000.0, use_qk_norm: bool = True, dropout: float = 0.0,
        tie_embeddings: bool = True, use_bias: bool = False,
        use_gradient_checkpointing: bool = False, checkpoint_every_n_layers: int = 1,
        truncated_bptt_steps: int | None = None, loop1_scale: float = 1.0,
        entry_shift: bool = False,
    ) -> None:
        """Build embedding, prelude, ELR conditioning modules, shared core, coda, and LM head."""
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
        self.collect_diagnostics = True  # StepRunner disables this on non-logged steps
        self._init_modules(**{k: v for k, v in locals().items() if k not in ("self", "__class__")})

    def _validate_args(
        self, n_pre: int, n_core: int, n_coda: int, num_loops: int, max_loops: int,
        tbptt: int | None,
    ) -> None:
        if min(n_pre, n_core, n_coda) < 0:
            raise ValueError("Layer counts must be non-negative.")
        if max_loops < 1 or not (1 <= num_loops <= max_loops):
            raise ValueError(f"Expected 1 <= num_loops <= max_loops, got {num_loops}/{max_loops}.")
        if tbptt is not None and tbptt < 1:
            raise ValueError(f"truncated_bptt_steps must be >= 1 or None, got {tbptt}.")

    def _init_modules(self, **kw: Any) -> None:
        self.rope = RotaryEmbedding(kw["model_dim"] // kw["num_heads"], kw["max_seq_len"], kw["rope_base"])  # noqa: E501
        blk_kw: dict[str, Any] = dict(
            model_dim=kw["model_dim"], num_heads=kw["num_heads"], num_kv_heads=kw["num_kv_heads"],
            ffn_hidden_dim=kw["ffn_hidden_dim"], num_routed_experts=kw["num_routed_experts"],
            num_shared_experts=kw["num_shared_experts"], top_k=kw["top_k"],
            expert_hidden_dim=kw["expert_hidden_dim"], use_qk_norm=kw["use_qk_norm"], use_rope=True,
            max_seq_len=kw["max_seq_len"], rope_base=kw["rope_base"], dropout=kw["dropout"],
            use_bias=kw["use_bias"], rope=self.rope,
        )
        d, c, r = kw["model_dim"], kw["d_cond"], kw["low_rank"]
        self.embedding = TokenEmbedding(kw["vocab_size"], d)
        self.loop_conditioner = LoopConditioner(d_cond=c, max_loops=kw["max_loops"])
        self.entry_modulation = EntryModulation(
            model_dim=d, d_cond=c, loop1_scale=kw["loop1_scale"], use_shift=kw["entry_shift"]
        )
        self.adaptive_delta = AdaptiveDeltaUpdate(model_dim=d, d_cond=c)
        self.input_block = nn.ModuleList([DecoderBlock(use_moe=kw["prelude_use_moe"], **blk_kw) for _ in range(kw["num_prelude_layers"])])  # noqa: E501
        self.shared_block = nn.ModuleList([ElrDecoderBlock(use_moe=kw["core_use_moe"], d_cond=c, low_rank=r, **blk_kw) for _ in range(kw["num_core_layers"])])  # noqa: E501
        self.output_block = nn.ModuleList([ElrDecoderBlock(use_moe=kw["coda_use_moe"], d_cond=c, low_rank=r, **blk_kw) for _ in range(kw["num_coda_layers"])])  # noqa: E501
        self.final_norm = RMSNorm(d, eps=1e-6)
        self.lm_head = CausalLmHead(d, kw["vocab_size"], tie_weight=self.embedding.weight if kw["tie_embeddings"] else None)  # noqa: E501

    def update_router_biases(self, expert_loads: list[Tensor], rate: float) -> None:
        """Update auxiliary-loss-free router biases across prelude, core, and coda MoE layers."""
        blocks = (*self.input_block, *self.shared_block, *self.output_block)
        moe_layers = [b.ffn for b in blocks if isinstance(b.ffn, DeepSeekMoE)]
        for moe_ffn, load in zip(moe_layers, expert_loads, strict=True):
            moe_ffn.update_router_bias(load, rate)

    def _run_layer(
        self, layer: nn.Module, hidden: Tensor, mask: Tensor | None, cond: Tensor | None, idx: int,
    ) -> dict[str, Any]:
        use_ckpt = (
            self.use_gradient_checkpointing and self.training
            and torch.is_grad_enabled() and idx % self.checkpoint_every_n_layers == 0
        )
        if not use_ckpt:
            return layer(hidden, attention_mask=mask) if cond is None else layer(hidden, cond=cond, attention_mask=mask)  # noqa: E501
        if cond is None:
            return checkpoint(lambda h, m, b=layer: b(h, attention_mask=m), hidden, mask, use_reentrant=False)  # noqa: E501
        return checkpoint(lambda h, c, m, b=layer: b(h, cond=c, attention_mask=m), hidden, cond, mask, use_reentrant=False)  # noqa: E501

    def _run_stack(
        self, blocks: nn.ModuleList, hidden: Tensor, mask: Tensor | None, cond: Tensor | None
    ) -> tuple[Tensor, Tensor, dict[str, Any]]:
        diag: dict[str, Any] = {k: [] for k in (*_LAYER_DIAG_KEYS, "expert_load")}
        moe_aux, last_w = hidden.new_zeros(()), hidden.new_zeros(())
        for idx, layer in enumerate(blocks):
            out = self._run_layer(layer, hidden, mask, cond, idx)
            hidden = out["output"]  # (B, T, D)
            for key in _LAYER_DIAG_KEYS:
                if key in out:
                    diag[key].append(out[key])
            last_w = out.get("weights", last_w)  # (B, H, T, T)
            if out.get("expert_load") is not None:
                diag["expert_load"].append(out["expert_load"])
                moe_aux = moe_aux + out["seq_aux_loss"]  # ()
        diag["last_attention_weights"] = last_w
        return hidden, moe_aux, diag

    def _step_loop(
        self, state: Tensor, h_in: Tensor, mask: Tensor | None, c_i: Tensor, loop_idx: int,
        is_detached: bool,
    ) -> tuple[Tensor, Tensor, dict[str, Any]]:
        s_tilde = state + h_in  # (B, T, D)
        with torch.no_grad() if is_detached else nullcontext():
            z_i = self.entry_modulation(s_tilde, h_in, c_i, loop_idx=loop_idx)  # (B, T, D)
            r_i, aux_i, diag_i = self._run_stack(self.shared_block, z_i, mask, c_i)
            nxt = self.adaptive_delta(state, r_i, s_tilde, c_i, loop_idx=loop_idx)  # (B, T, D)
        return (nxt.detach() if is_detached else nxt), aux_i, diag_i

    def _run_loops(
        self, h_in: Tensor, mask: Tensor | None, k: int
    ) -> tuple[Tensor, Tensor, Tensor, dict[str, Any]]:
        state, total_aux, c_last = h_in, h_in.new_zeros(()), None  # (B, T, D), ()
        merged: dict[str, Any] = {
            **{key: [] for key in (*_LAYER_DIAG_KEYS, "expert_load")},
            "last_attention_weights": h_in.new_zeros(()),
            "loop_act_rms": [], "loop_state_delta_norm": [],
        }
        loads_per_loop: list[list[Tensor]] = []
        tbptt = self.truncated_bptt_steps
        for loop_idx in range(1, k + 1):
            is_detached = self.training and tbptt is not None and loop_idx <= k - tbptt
            c_i = self.loop_conditioner(loop_idx, k, self.max_loops)  # (1, 1, C)
            c_last = c_i if loop_idx == k else c_last
            prev_state = state  # (B, T, D)
            state, aux_i, diag_i = self._step_loop(state, h_in, mask, c_i, loop_idx, is_detached)
            if self.collect_diagnostics:
                s_f, p_f = state.detach().float(), prev_state.detach().float()
                merged["loop_act_rms"].append(torch.sqrt(s_f.pow(2).mean()))  # ()
                merged["loop_state_delta_norm"].append((s_f - p_f).norm() / p_f.norm().clamp_min(1e-8))  # noqa: E501
            total_aux = total_aux + aux_i  # ()
            for key in _LAYER_DIAG_KEYS:
                merged[key].extend(diag_i[key])
            if diag_i["expert_load"]:
                loads_per_loop.append(diag_i["expert_load"])
            merged["last_attention_weights"] = diag_i["last_attention_weights"]
        if loads_per_loop:
            merged["expert_load"] = [
                torch.stack([ld[i].detach().float() for ld in loads_per_loop]).mean(dim=0)
                for i in range(len(loads_per_loop[0]))
            ]
        assert c_last is not None
        return state, c_last, total_aux, merged

    def forward(
        self, input_ids: Tensor, attention_mask: Tensor | None = None,
        num_loops: int | None = None, return_hidden: bool = False,
    ) -> dict[str, Any]:
        """Run ELR looped forward pass and return logits, aux losses, and diagnostics."""
        k = self.num_loops if num_loops is None else num_loops
        if not (1 <= k <= self.max_loops):
            raise ValueError(f"Expected 1 <= num_loops <= {self.max_loops}, got {k}.")
        # Step 1: embed tokens and run unconditioned prelude stack.
        embedded = self.embedding(input_ids)  # (B, T, D)
        h_in, pre_aux, pre_d = self._run_stack(self.input_block, embedded, attention_mask, None)
        # Step 2: run recurrent conditioned shared core with adaptive delta updates.
        state, c_last, loop_aux, loop_d = self._run_loops(h_in, attention_mask, k)
        # Step 3: run coda conditioned on c_k, apply final norm, and project to logits.
        hidden, coda_aux, coda_d = self._run_stack(self.output_block, state, attention_mask, c_last)
        hidden = self.final_norm(hidden)  # (B, T, D)
        logits = None if return_hidden else self.lm_head(hidden)  # (B, T, V) | None
        diag: dict[str, Any] = {k: pre_d[k] + loop_d[k] + coda_d[k] for k in (*_LAYER_DIAG_KEYS, "expert_load")}  # noqa: E501
        diag["last_attention_weights"] = coda_d["last_attention_weights"] if len(self.output_block) > 0 else loop_d["last_attention_weights"]  # noqa: E501
        diag["loop_act_rms"], diag["loop_state_delta_norm"] = loop_d["loop_act_rms"], loop_d["loop_state_delta_norm"]  # noqa: E501
        diag["expected_loop_depth"] = h_in.new_tensor(float(k))  # ()
        res: dict[str, Any] = {"logits": logits, "aux_losses": {"moe_balance": pre_aux + loop_aux + coda_aux}, "diagnostics": diag}  # noqa: E501
        if return_hidden:
            res["hidden_states"] = hidden  # (B, T, D)
        return res
