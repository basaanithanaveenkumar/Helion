"""Unit tests for ``CompileTargets`` leaf selection and in-place leaf compilation."""

import warnings

import torch
import torch.nn as nn

from helion.nn.layers.attention.grouped_query_attention import GroupedQueryAttention
from helion.nn.layers.attention.sliding_window_attention import SlidingWindowAttention
from helion.nn.layers.feedforward.swiglu import SwiGLU
from helion.nn.layers.looping.adaptive_delta_update import AdaptiveDeltaUpdate
from helion.nn.layers.looping.entry_modulation import EntryModulation
from helion.nn.layers.looping.loop_conditioned_sublayer import LoopConditionedSublayer
from helion.nn.layers.normalization.rms_norm import RMSNorm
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


def test_find_leaves_elr_includes_norms_and_loop_leaves_without_nested_qk_norms() -> None:
    """find_leaves selects standalone RMSNorm/ELR leaves and skips nested q_norm/k_norm."""
    model = _tiny_elr_model()
    leaves = CompileTargets.find_leaves(model)
    types = {type(mod) for _, mod in leaves}
    assert RMSNorm in types
    assert AdaptiveDeltaUpdate in types
    assert EntryModulation in types
    assert LoopConditionedSublayer in types

    fqns = [fqn for fqn, _ in leaves]
    assert not any(fqn.endswith((".q_norm", ".k_norm")) for fqn in fqns)
    attn_prefixes = tuple(
        f"{fqn}."
        for fqn, mod in leaves
        if isinstance(mod, (GroupedQueryAttention, SlidingWindowAttention))
    )
    assert attn_prefixes
    assert not any(fqn.startswith(attn_prefixes) for fqn in fqns)


def test_compile_leaves_elr_preserves_state_dict_and_avoids_recompile_limit_warnings() -> None:
    """compile_leaves preserves exact state_dict keys and emits zero recompile_limit warnings."""
    torch.manual_seed(5)
    model = _tiny_elr_model()
    keys_before = list(model.state_dict().keys())

    compiled_count = CompileTargets.compile_leaves(model)
    assert compiled_count > 0
    assert list(model.state_dict().keys()) == keys_before
    assert not any("_orig_mod." in k for k in model.state_dict())

    tokens = torch.randint(0, 32, (2, 12))
    model.train()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for k in (1, 2):
            model(token_ids=tokens, num_loops=k)["logits"].float().pow(2).mean().backward()

    recompile_warnings = [w for w in caught if "recompile_limit" in str(w.message)]
    assert recompile_warnings == []


def test_compile_leaves_passes_dynamic_true_only_for_routed_experts() -> None:
    """Spec 2.10: compile_leaves calls compile(dynamic=True) only on '.routed_experts.' leaves."""
    from helion.nn.blocks.moe.deepseek_moe import DeepSeekMoE

    class _MixModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dense_ffn = SwiGLU(16, 32, use_fused_projections=True)
            self.moe = DeepSeekMoE(
                model_dim=16,
                expert_hidden_dim=20,
                num_routed_experts=2,
                top_k=1,
                num_shared_experts=1,
            )

    model = _MixModel()
    recorded: dict[str, dict[str, object]] = {}
    for fqn, mod in CompileTargets.find_leaves(model):

        def _make_recorder(name: str) -> object:
            def _record(**kwargs: object) -> None:
                recorded[name] = dict(kwargs)

            return _record

        mod.compile = _make_recorder(fqn)  # type: ignore[method-assign]

    count = CompileTargets.compile_leaves(model)
    assert count == len(recorded)
    assert "dense_ffn" in recorded
    assert recorded["dense_ffn"].get("dynamic") is not True
    routed_keys = [k for k in recorded if ".routed_experts." in k]
    assert len(routed_keys) == 2
    for key in routed_keys:
        assert recorded[key].get("dynamic") is True, key


def test_compile_leaves_root_deepseek_moe_sets_dynamic_only_on_routed_experts() -> None:
    """Spec 2.11: root DeepSeekMoE compiles routed_experts.* with dynamic=True, shared static."""
    from helion.nn.blocks.moe.deepseek_moe import DeepSeekMoE

    moe = DeepSeekMoE(
        model_dim=16,
        expert_hidden_dim=20,
        num_routed_experts=2,
        top_k=1,
        num_shared_experts=1,
    )
    recorded: dict[str, dict[str, object]] = {}
    for fqn, mod in CompileTargets.find_leaves(moe):

        def _make_recorder(name: str) -> object:
            def _record(**kwargs: object) -> None:
                recorded[name] = dict(kwargs)

            return _record

        mod.compile = _make_recorder(fqn)  # type: ignore[method-assign]

    count = CompileTargets.compile_leaves(moe)
    assert count == 3
    assert set(recorded.keys()) == {"routed_experts.0", "routed_experts.1", "shared_experts.0"}
    assert recorded["routed_experts.0"] == {"dynamic": True}
    assert recorded["routed_experts.1"] == {"dynamic": True}
    assert recorded["shared_experts.0"] == {}


def test_compile_leaves_scales_dynamo_limits_for_deep_models() -> None:
    """compile_leaves raises recompile_limit above 2x max leaves per class for deep stacks."""
    deep = nn.Sequential(*[RMSNorm(8) for _ in range(40)])
    for mod in deep:
        mod.compile = lambda **_kw: None  # type: ignore[method-assign]
    count = CompileTargets.compile_leaves(deep)
    assert count == 40
    assert torch._dynamo.config.recompile_limit >= 96
    if hasattr(torch._dynamo.config, "accumulated_recompile_limit"):
        assert torch._dynamo.config.accumulated_recompile_limit >= 160


def test_find_leaves_includes_standalone_fp8_linears_without_double_selecting_nested() -> None:
    """Standalone MXLinear/Float8Linear (e.g. DeepSeekMtpStage.proj) is selected once."""

    class MXLinear(nn.Linear):
        pass

    class _MtpLike(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = MXLinear(16, 8, bias=False)
            self.ffn = SwiGLU(8, 16, use_fused_projections=True)
            self.ffn.gate_up = MXLinear(8, 32, bias=False)
            self.plain = nn.Linear(8, 8, bias=False)

    names = [fqn for fqn, _ in CompileTargets.find_leaves(_MtpLike())]
    assert names == ["proj", "ffn"]
