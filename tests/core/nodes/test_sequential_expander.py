"""Unit and integration tests for Section 9.3 SequentialModelExpander and model YAMLs."""

from pathlib import Path
from typing import Any

import pytest
import torch

import helion.nn.blocks  # noqa: F401
import helion.nn.layers  # noqa: F401
from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.core.errors.cycle_error import CycleError
from helion.core.errors.unknown_reference_error import UnknownReferenceError
from helion.core.errors.unknown_type_error import UnknownTypeError
from helion.core.nodes.graph_module import GraphModule
from helion.core.nodes.graph_validator import GraphValidator
from helion.core.nodes.recipe_runner import RecipeRunner
from helion.core.nodes.sequential_expander import SequentialModelExpander

CONFIGS_DIR = Path(__file__).resolve().parents[3] / "configs"
_TINY_VARS: dict[str, Any] = {"max_seq_len": 16, "num_heads": 4, "num_kv_heads": 2,
                              "dropout": 0.0, "use_qk_norm": True, "logit_softcap": None}
_TINY_OPS: dict[str, dict[str, Any]] = {
    "norm": {"type": "rms_norm", "eps": 1.0e-6}, "ffn": {"type": "swiglu_ffn", "hidden_dim": 32},
    "self_attn": {"type": "grouped_query_attention", "num_heads": "${num_heads}",
                  "num_kv_heads": "${num_kv_heads}", "use_qk_norm": "${use_qk_norm}",
                  "dropout": "${dropout}", "logit_softcap": "${logit_softcap}",
                  "positional_encoding": {"type": "rope", "max_seq_len": "${max_seq_len}",
                                          "theta": 10000.0}},
}
_TINY_SEQ: list[dict[str, Any]] = [
    {"name": "embed", "type": "token_embedding_block"},
    {"name": "dense_layers", "type": "dense_layer", "repeat": 2},
    {"name": "moe_layers", "type": "moe_layer", "repeat": 3, "collect": ["aux_loss"]},
    {"name": "norm", "type": "output_norm", "eps": 1.0e-6},
    {"name": "lm_head", "type": "causal_lm_head", "use_norm": False},
    {"name": "mtp_head", "type": "mtp_head", "num_offsets": 2, "use_norm": False,
     "inputs": {"tokens": "norm.tokens"}},
]
_STD_ORDER = ["embed", "dense_layers", "moe_layers", "norm", "lm_head", "mtp_head"]
_LOOP_ORDER = ["embed", "prelude", "core", "coda", "norm", "lm_head", "mtp_head"]
_TINY_OUTS: dict[str, dict[str, Any]] = {
    "logits": {"from": "lm_head.logits", "shape": ["B", "T", "V"], "dtype": "floating"},
    "mtp_logits": {"from": "mtp_head.mtp_logits", "shape": ["B", "T", "V"], "dtype": "floating"},
    "aux_loss": {"from": "moe_layers.aux_loss", "shape": ["L"], "dtype": "floating"},
}


def _tiny_sequential_spec(
    norm_pos: str | None = "pre", order: list[str] | None = None
) -> dict[str, Any]:
    """Return a tiny CPU Section 9.3 sequential model spec with defaults, vars, and collect."""
    ops = {k: dict(v) for k, v in _TINY_OPS.items()}
    ops["self_attn"]["positional_encoding"] = dict(_TINY_OPS["self_attn"]["positional_encoding"])
    dense_blk: dict[str, Any] = {"type": "transformer_layer", "ops": ops,
                                 "operation_order": order or ["norm", "self_attn", "norm", "ffn"]}
    if norm_pos is not None:
        dense_blk["norm_position"] = norm_pos
    moe_ffn = {"type": "moe_ffn", "expert_hidden_dim": 16, "num_routed_experts": 4,
               "num_shared_experts": 1, "top_k": 4}
    return {
        "defaults": {"model_dim": 16, "vocab_size": 32}, "vars": dict(_TINY_VARS),
        "blocks": {"dense_layer": dense_blk,
                   "moe_layer": {"base": "dense_layer", "overrides": {"ops.ffn": moe_ffn}}},
        "models": {"tiny_seq_lm": {"inputs": {"token_ids": {"shape": ["B", "T"], "dtype": "int64"}},
                                   "sequence": [dict(s) for s in _TINY_SEQ],
                                   "outputs": dict(_TINY_OUTS)}},
    }


def test_is_sequential_model_defaults_autofill_var_sub_and_top_keys() -> None:
    """Requirement: §9.3/§9.6 — models: detection, defaults, typed ${var}, top-level schema."""
    exp = SequentialModelExpander()
    assert exp.is_sequential_model({"models": {"m": {}}}) is True
    assert exp.is_sequential_model({"nodes": {"n": {}}}) is False
    assert exp.is_sequential_model({"models": {"m": {}}, "nodes": {"n": {}}}) is False
    spec = _tiny_sequential_spec()
    spec["models"]["tiny_seq_lm"]["sequence"][-1]["vocab_size"] = 48
    _, expanded, merged = exp.expand(spec)
    emb_n = expanded["nodes"]["embed"]
    assert emb_n["model_dim"] == 16 and emb_n["vocab_size"] == 32
    assert "vocab_size" not in expanded["nodes"]["norm"]
    assert expanded["nodes"]["mtp_head"]["vocab_size"] == 48
    attn = merged["dense_layer"]["nodes"]["self_attn_1"]
    assert attn["model_dim"] == 16 and attn["use_qk_norm"] is True and attn["logit_softcap"] is None
    assert isinstance(attn["num_heads"], int) and not isinstance(attn["num_heads"], bool)
    assert isinstance(attn["dropout"], float) and attn["dropout"] == 0.0
    bad = _tiny_sequential_spec()
    bad["models"]["tiny_seq_lm"]["sequence"][0]["vocab_size"] = "${missing_var}"
    with pytest.raises(ConfigSchemaError, match="missing_var"):
        exp.expand(bad)
    with pytest.raises(ConfigSchemaError, match="default"):
        exp.expand({"default": {"model_dim": 16}, **_tiny_sequential_spec()})


def test_block_base_dotted_overrides_missing_intermediate_and_errors() -> None:
    """Requirement: §9.3/§9.6 — base + nested dotted overrides, aux_loss port, base errors."""
    exp = SequentialModelExpander()
    _, _, merged = exp.expand(_tiny_sequential_spec())
    assert merged["dense_layer"]["nodes"]["ffn_3"]["type"] == "swiglu"
    assert "aux_loss" not in merged["dense_layer"]["outputs"]
    assert merged["moe_layer"]["nodes"]["ffn_3"]["type"] == "deepseek_moe"
    exp_aux = {"from": "ffn_3.seq_aux_loss", "shape": [], "dtype": "floating"}
    assert merged["moe_layer"]["outputs"]["aux_loss"] == exp_aux
    raw_b = {"p": {"ops": {}}, "c": {"base": "p", "overrides": {"ops.new_sub.alpha": 7}}}
    assert exp._resolve_block("c", raw_b, set())["ops"]["new_sub"]["alpha"] == 7
    cyc = _tiny_sequential_spec()
    cyc["blocks"] = {"a": {"base": "b"}, "b": {"base": "a"}}
    with pytest.raises(CycleError, match="Circular block"):
        exp.expand(cyc)
    unk = _tiny_sequential_spec()
    unk["blocks"]["moe_layer"]["base"] = "nonexistent_base_block"
    with pytest.raises(UnknownTypeError, match="nonexistent_base_block"):
        exp.expand(unk)


def test_transformer_layer_norm_position_cross_attn_theta_eps_and_ops() -> None:
    """Requirement: §9.3 — norm_position pre|post, cross_attn context port, theta/eps, ops."""
    exp = SequentialModelExpander()
    _, expanded, pre = exp.expand(_tiny_sequential_spec("pre"))
    pre_n = pre["dense_layer"]["nodes"]
    assert pre_n["res_1"]["inputs"] == {"left": "tokens", "right": "self_attn_1.output"}
    assert pre_n["res_3"]["inputs"] == {"left": "res_1.output", "right": "ffn_3.output"}
    assert pre_n["norm_0"]["eps"] == 1.0e-6 and expanded["nodes"]["norm"]["eps"] == 1.0e-6
    assert pre_n["self_attn_1"]["use_rope"] is True and pre_n["self_attn_1"]["rope_base"] == 10000.0
    _, _, post = exp.expand(_tiny_sequential_spec("post", ["self_attn", "norm", "ffn", "norm"]))
    assert post["dense_layer"]["outputs"]["tokens"]["from"] == "norm_3.output"
    assert post["dense_layer"]["nodes"]["res_2"]["inputs"]["left"] == "norm_1.output"
    x_ops = {"norm": {"type": "rms_norm", "eps": 1e-6},
             "cross_attn": {"type": "grouped_query_attention", "num_heads": 4, "num_kv_heads": 2}}
    x_blk = exp._expand_transformer_layer("x", {
        "norm_position": "pre", "operation_order": ["norm", "cross_attn"], "ops": x_ops,
    }, {"model_dim": 16})
    assert x_blk["inputs"]["context"] == {"shape": ["B", "S", "D"], "dtype": "floating"}
    assert x_blk["nodes"]["cross_attn_1"]["inputs"] == {"tokens": "norm_0.output",
                                                        "context": "context"}
    for bad_pos in (None, "auto"):
        with pytest.raises(ConfigSchemaError, match="norm_position"):
            exp.expand(_tiny_sequential_spec(bad_pos))
    with pytest.raises(ConfigSchemaError, match="unused"):
        exp.expand(_tiny_sequential_spec("pre", ["norm", "self_attn"]))
    missing = _tiny_sequential_spec("pre")
    del missing["blocks"]["dense_layer"]["ops"]["ffn"]
    with pytest.raises(ConfigSchemaError, match="missing"):
        exp.expand(missing)


def test_sequence_wiring_collect_schema_checks_and_end_to_end_graph_module() -> None:
    """Requirement: §9.3/§9.6 — sequence/collect checks, use_norm=False, and GraphModule."""
    torch.manual_seed(301)
    exp = SequentialModelExpander()
    bad_seq = _tiny_sequential_spec()
    bad_seq["models"]["tiny_seq_lm"]["sequence"][1]["repeats"] = 3
    with pytest.raises(ConfigSchemaError, match="repeats"):
        exp.expand(bad_seq)
    rep1 = _tiny_sequential_spec()
    rep1["models"]["tiny_seq_lm"]["sequence"][2]["repeat"] = 1
    _, rep1_exp, rep1_m = exp.expand(rep1)
    with pytest.raises(ConfigSchemaError, match="collect"):
        GraphValidator(rep1_m).validate(rep1_exp, level="model", node_path="tiny_seq_lm")
    bad_col = _tiny_sequential_spec()
    bad_col["models"]["tiny_seq_lm"]["sequence"][1]["collect"] = ["aux_loss"]
    _, bad_exp, bad_m = exp.expand(bad_col)
    with pytest.raises(UnknownReferenceError, match="aux_loss"):
        GraphValidator(bad_m).validate(bad_exp, level="model", node_path="tiny_seq_lm")
    name, expanded, merged = exp.expand(_tiny_sequential_spec())
    assert expanded["nodes"]["mtp_head"]["inputs"] == {"hidden_states": "norm.tokens"}
    gm = GraphModule(expanded, level="model", node_path=name, block_defs=merged, attach_hooks=True)
    assert gm.dense_layers[0].norm_0.weight is not gm.dense_layers[0].norm_2.weight
    assert gm.lm_head.final_norm is None and gm.mtp_head.shared_norm is None
    out = gm(torch.randint(0, 32, (2, 6), dtype=torch.int64))
    assert out["logits"].shape == (2, 6, 32) and out["aux_loss"].shape == (3,)
    mtp_mean = sum(val.mean() for val in out["mtp_logits"].values())
    (out["logits"].mean() + mtp_mean + out["aux_loss"].sum()).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in gm.parameters())


@pytest.mark.parametrize(("yaml_name", "expected_name", "expected_order"), [
    ("deepseek_v4_pro_moe.yaml", "deepseek_v4_pro_moe", _STD_ORDER),
    ("looped_helion_lm.yaml", "looped_helion_lm", _LOOP_ORDER),
    ("looped_helion_lm_adaptive.yaml", "looped_helion_lm_adaptive", _LOOP_ORDER),
    ("example.yaml", "example_lm", _STD_ORDER),
])
def test_repository_sequential_model_and_example_block_yamls_validate(
    yaml_name: str, expected_name: str, expected_order: list[str]
) -> None:
    """Requirement: §9.3/§9.6 — all 4 sequential model YAMLs and blocks/example.yaml validate."""
    runner = RecipeRunner(CONFIGS_DIR)
    block_defs = runner.load_block_defs()
    ex = GraphValidator(block_defs).validate(block_defs["example"], "block", "example")
    assert ex == ["attn_norm", "self_attn", "residual"]
    raw = runner.load_yaml(CONFIGS_DIR / "models" / yaml_name)
    model_name, expanded, merged = SequentialModelExpander().expand(raw, block_defs)
    assert model_name == expected_name and expanded["outputs"]["aux_loss"]["shape"] == ["L"]
    validator = GraphValidator(merged)
    for blk_name, blk_spec in merged.items():
        validator.validate(blk_spec, level="block", node_path=blk_name)
    assert validator.validate(expanded, level="model", node_path=model_name) == expected_order
