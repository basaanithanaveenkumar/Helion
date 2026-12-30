"""Unit tests for ``CompileTargets`` leaf selection and in-place leaf compilation."""

import torch
import torch.nn as nn

from helion.nn.layers.attention.grouped_query_attention import GroupedQueryAttention
from helion.nn.layers.attention.sliding_window_attention import SlidingWindowAttention
from helion.nn.layers.feedforward.swiglu import SwiGLU
from helion.training.engine.compile_targets import CompileTargets


class _TinyStack(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(16)
        self.gqa = GroupedQueryAttention(16, 2, 2, use_fused_projections=True)
        self.swa = SlidingWindowAttention(16, 2, 2, window_size=4, use_fused_projections=True)
        self.ffn = SwiGLU(16, 32, use_fused_projections=True)
        self.head = nn.Linear(16, 8)


def test_find_leaves_selects_only_attention_and_swiglu() -> None:
    names = [fqn for fqn, _ in CompileTargets.find_leaves(_TinyStack())]
    assert names == ["gqa", "swa", "ffn"]


def test_compile_leaves_is_in_place_and_returns_zero_without_leaves() -> None:
    model = _TinyStack()
    keys = list(model.state_dict().keys())
    assert CompileTargets.compile_leaves(model) == 3
    assert list(model.state_dict().keys()) == keys
    assert not any("_orig_mod." in k for k in model.state_dict())
    assert torch._dynamo.config.recompile_limit >= 16
    assert CompileTargets.compile_leaves(nn.Sequential(nn.Linear(4, 4))) == 0


def _tiny_elr_model() -> nn.Module:
    """Build a tiny checkpointed G/W/L ELR GraphModule (prelude / looped core / coda)."""
    from helion.core.nodes.graph_module import GraphModule
    from helion.core.nodes.sequential_model_expander import SequentialModelExpander

    ffn = {"type": "swiglu_ffn", "hidden_dim": 32, "bias": False, "dropout": 0.0,
           "use_fused_projections": True}
    norm = {"type": "rms_norm", "eps": 1e-6}

    def layer(attn: dict) -> dict:
        order = ["norm", "self_attn", "norm", "ffn"]
        return {"type": "transformer_layer", "operation_order": order,
                "ops": {"norm": norm, "self_attn": attn, "ffn": ffn}}

    base_attn = {"num_heads": 2, "num_kv_heads": 2, "is_causal": True, "qk_norm": norm,
                 "bias": False, "dropout": 0.0, "use_fused_projections": True}
    gqa = {"type": "grouped_query_attention", **base_attn}
    swa = {"type": "sliding_window_attention", "window_size": 4, **base_attn}
    io = {"shape": ["B", "T", "D"], "dtype": "floating"}
    stage = {"inputs": {"tokens": io}, "sequence": [
        {"name": "g0", "type": "G", "stack": 2}, {"name": "l1", "type": "L", "stack": 2}],
        "outputs": {"tokens": {"from": "l1.tokens", **io}}}
    raw = {
        "defaults": {"model_dim": 16, "vocab_size": 32, "max_seq_len": 32, "num_layers": 12,
                     "effective_depth": 16,
                     "positional_encoding": {"type": "rope", "theta": 10000.0}},
        "blocks": {"G": layer(gqa), "L": layer(swa), "stage": stage},
        "models": {"m": {
            "inputs": {"token_ids": {"shape": ["B", "T"], "dtype": "int64"}},
            "sequence": [
                {"name": "embed", "type": "token_embedding_block"},
                {"name": "prelude", "type": "stage"},
                {"name": "core", "type": "stage", "loop": 2, "loop_mode": "elr", "max_loops": 2,
                 "d_cond": 8, "low_rank": 4},
                {"name": "coda", "type": "stage"},
                {"name": "final_norm", "type": "output_norm", "eps": 1e-6},
                {"name": "lm_head", "type": "causal_lm_head", "tie_embeddings": False},
            ],
            "outputs": {"logits": {"from": "lm_head.logits", "shape": ["B", "T", "V"],
                                   "dtype": "floating"}},
        }},
    }
    _, spec, blocks = SequentialModelExpander().expand(raw)
    return GraphModule(spec, level="model", block_defs=blocks)


def test_leaf_compile_matches_eager_grads_under_checkpointed_elr_training() -> None:
    """Checkpointed train-mode backward through compiled leaves matches eager gradients."""
    from helion.training.engine.model_preparer import ModelPreparer
    from helion.training.engine.train_config import TrainConfig

    torch.manual_seed(3)
    eager = _tiny_elr_model()
    compiled = _tiny_elr_model()
    compiled.load_state_dict(eager.state_dict())
    cfg = TrainConfig(use_gradient_checkpointing=True, checkpoint_every_n_layers=2)
    eager = ModelPreparer.prepare(eager, cfg, torch.device("cpu"))
    compiled = ModelPreparer.prepare(
        compiled, cfg.model_copy(update={"use_compile": True}), torch.device("cpu")
    )
    tokens = torch.randint(0, 32, (2, 12))
    for model in (eager, compiled):
        model.train()
        for k in (1, 2):
            model(token_ids=tokens, num_loops=k)["logits"].float().pow(2).mean().backward()
    for (name, p_e), (_, p_c) in zip(
        eager.named_parameters(), compiled.named_parameters(), strict=True
    ):
        if p_e.grad is None:
            assert p_c.grad is None, name
            continue
        torch.testing.assert_close(p_c.grad, p_e.grad, atol=1e-5, rtol=1e-4, msg=name)
