"""Unit and integration tests for Section 9.3 SequentialModelExpander, stack/loop, and YAMLs."""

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
from helion.core.nodes.sequential_model_expander import SequentialModelExpander

CONFIGS_DIR = Path(__file__).resolve().parents[3] / "configs"
_FLT_3D: dict[str, Any] = {"shape": ["B", "T", "D"], "dtype": "floating"}
_FLT_V: dict[str, Any] = {"shape": ["B", "T", "V"], "dtype": "floating"}
_IDS_2D: dict[str, Any] = {"shape": ["B", "T"], "dtype": "int64"}
_TINY_VARS: dict[str, Any] = {"max_seq_len": 16, "num_heads": 4, "num_kv_heads": 2,
                              "dropout": 0.0, "logit_softcap": None}
_STD_ORDER = ["embed", "dense_layers", "moe_layers", "final_norm", "lm_head", "mtp_head"]
_LOOP_ORDER = ["embed", "prelude", "core", "coda", "final_norm", "lm_head", "mtp_head"]


def _tiny_sequential_spec(order: list[str] | None = None) -> dict[str, Any]:
    """Return a tiny CPU Section 9.3 sequential model spec with derived norm_position & stack."""
    ops: dict[str, dict[str, Any]] = {
        "norm": {"type": "rms_norm", "eps": 1.0e-6},
        "ffn": {"type": "swiglu_ffn", "hidden_dim": 32, "bias": False},
        "self_attn": {"type": "grouped_query_attention", "num_heads": "${num_heads}",
                      "num_kv_heads": "${num_kv_heads}", "is_causal": True, "bias": False,
                      "qk_norm": {"type": "rms_norm", "eps": 1.0e-6}, "dropout": "${dropout}",
                      "logit_softcap": "${logit_softcap}",
                      "positional_encoding": {"type": "rope", "max_seq_len": "${max_seq_len}",
                                              "theta": 10000.0}},
    }
    dense = {"type": "transformer_layer", "ops": ops,
             "operation_order": order or ["norm", "self_attn", "norm", "ffn"]}
    moe = {"type": "moe_ffn", "expert_hidden_dim": 16, "num_routed_experts": 4,
           "num_shared_experts": 1, "top_k": 4, "bias": False}
    seq = [{"name": "embed", "type": "token_embedding_block"},
           {"name": "dense_layers", "type": "dense_layer", "stack": 2},
           {"name": "moe_layers", "type": "moe_layer", "stack": 3, "collect": ["aux_loss"]},
           {"name": "final_norm", "type": "output_norm", "eps": 1.0e-6},
           {"name": "lm_head", "type": "causal_lm_head", "use_norm": False},
           {"name": "mtp_head", "type": "mtp_head", "num_offsets": 2, "use_norm": False,
            "inputs": {"tokens": "final_norm.tokens"}}]
    outs = {"logits": {"from": "lm_head.logits", **_FLT_V},
            "mtp_logits": {"from": "mtp_head.mtp_logits", **_FLT_V},
            "aux_loss": {"from": "moe_layers.aux_loss", "shape": ["L"], "dtype": "floating"}}
    return {"defaults": {"model_dim": 16, "vocab_size": 32, "num_layers": 5},
            "vars": dict(_TINY_VARS),
            "blocks": {"dense_layer": dense,
                       "moe_layer": {"base": "dense_layer", "overrides": {"ops.ffn": moe}}},
            "models": {"tiny_seq_lm": {"inputs": {"token_ids": _IDS_2D},
                                       "sequence": seq, "outputs": outs}}}


def _tiny_recurrent_spec() -> dict[str, Any]:
    """Return a tiny recurrent-depth spec using sequence-body recurrent_core + loop: 3."""
    core = {"inputs": {"state": _FLT_3D, "input": _FLT_3D},
            "sequence": [{"name": "inject", "type": "normalized_add", "eps": 1.0e-6, "scale": 1.5,
                          "inputs": {"state": "state", "input": "input"}},
                         {"name": "layers", "type": "dense_layer", "stack": 2},
                         {"name": "state_norm", "type": "l2_norm", "eps": 1.0e-6, "scale": 1.5}],
            "outputs": {"state": {"from": "state_norm.output", **_FLT_3D}}}
    seq = [{"name": "embed", "type": "token_embedding_block"},
           {"name": "prelude", "type": "dense_layer", "stack": 2},
           {"name": "core", "type": "recurrent_core", "loop": 3,
            "inputs": {"state": "prelude.tokens", "input": "prelude.tokens"}},
           {"name": "coda", "type": "dense_layer", "inputs": {"tokens": "core.state"}},
           {"name": "final_norm", "type": "output_norm", "eps": 1.0e-6},
           {"name": "lm_head", "type": "causal_lm_head", "use_norm": False}]
    outs = {"logits": {"from": "lm_head.logits", **_FLT_V},
            "state": {"from": "core.state", **_FLT_3D}}
    dense_blk = _tiny_sequential_spec()["blocks"]["dense_layer"]
    return {"defaults": {"model_dim": 16, "vocab_size": 32, "num_layers": 5, "effective_depth": 9},
            "vars": dict(_TINY_VARS),
            "blocks": {"dense_layer": dense_blk, "recurrent_core": core},
            "models": {"tiny_rec_lm": {"inputs": {"token_ids": _IDS_2D},
                                       "sequence": seq, "outputs": outs}}}


@pytest.mark.parametrize("bad_default", ["dropout", "bias", "eps"])
def test_schema_rejections_repeat_defaults_placeholders_depths_and_pe(bad_default: str) -> None:
    """Requirement: §9.3/§9.6 — rejects bare repeat, bad defaults, <from_code>, depths, mixed PE."""
    exp = SequentialModelExpander()
    rep_spec = _tiny_sequential_spec()
    rep_spec["models"]["tiny_seq_lm"]["sequence"][1] = {"name": "d", "type": "dense_layer",
                                                        "repeat": 2}
    with pytest.raises(ConfigSchemaError, match=r"stack.*loop|loop.*stack"):
        exp.expand(rep_spec)
    both = _tiny_sequential_spec()
    both["models"]["tiny_seq_lm"]["sequence"][1].update({"stack": 2, "loop": 2})
    with pytest.raises(ConfigSchemaError, match="both"):
        exp.expand(both)
    bad_def = _tiny_sequential_spec()
    bad_def["defaults"][bad_default] = 0.0
    with pytest.raises(ConfigSchemaError, match=bad_default):
        exp.expand(bad_def)
    ph = _tiny_sequential_spec()
    ph["blocks"]["dense_layer"]["ops"]["norm"]["eps"] = "<from_code>"
    with pytest.raises(ConfigSchemaError, match="<from_code>"):
        exp.expand(ph)
    bad_nl, bad_eff = _tiny_sequential_spec(), _tiny_recurrent_spec()
    bad_nl["defaults"]["num_layers"], bad_eff["defaults"]["effective_depth"] = 99, 99
    with pytest.raises(ConfigSchemaError, match="num_layers"):
        exp.expand(bad_nl)
    with pytest.raises(ConfigSchemaError, match="effective_depth"):
        exp.expand(bad_eff)
    mix_pe = _tiny_sequential_spec()
    mix_pe["defaults"]["positional_encoding"] = {"type": "rope", "theta": 10000.0}
    mix_pe["models"]["tiny_seq_lm"]["sequence"][0]["positional_encoding"] = "sinusoidal"
    with pytest.raises(ConfigSchemaError, match="mixed"):
        exp.expand(mix_pe)


def test_defaults_var_sub_derived_norm_base_overrides_and_stack_graph_module() -> None:
    """Requirement: §9.3/§9.6 — defaults, ${var}, base overrides, derived pre/post, stack run."""
    torch.manual_seed(301)
    exp = SequentialModelExpander()
    assert exp.is_sequential_model({"models": {"m": {}}}) and not exp.is_sequential_model(
        {"nodes": {"n": {}}}
    )
    assert exp.expand(_tiny_sequential_spec(["self_attn", "norm", "ffn", "norm"]))[2][
        "dense_layer"
    ]["norm_position"] == "post"
    cyc, unk = _tiny_sequential_spec(), _tiny_sequential_spec()
    cyc["blocks"] = {"a": {"base": "b"}, "b": {"base": "a"}}
    unk["blocks"]["moe_layer"]["base"] = "nonexistent_base_block"
    with pytest.raises(CycleError, match="Circular block"):
        exp.expand(cyc)
    with pytest.raises(UnknownTypeError, match="nonexistent_base_block"):
        exp.expand(unk)
    bad_col = _tiny_sequential_spec()
    bad_col["models"]["tiny_seq_lm"]["sequence"][1]["collect"] = ["aux_loss"]
    _, bad_exp, bad_m = exp.expand(bad_col)
    with pytest.raises(UnknownReferenceError, match="aux_loss"):
        GraphValidator(bad_m).validate(bad_exp, level="model", node_path="tiny_seq_lm")

    name, expanded, merged = exp.expand(_tiny_sequential_spec())
    assert merged["dense_layer"]["norm_position"] == "pre"
    assert expanded["nodes"]["mtp_head"]["inputs"] == {"hidden_states": "final_norm.tokens"}
    gm = GraphModule(expanded, level="model", node_path=name, block_defs=merged, attach_hooks=True)
    out = gm(torch.randint(0, 32, (2, 6), dtype=torch.int64))
    assert out["logits"].shape == (2, 6, 32) and out["aux_loss"].shape == (3,)
    mtp_loss = sum(v.mean() for v in out["mtp_logits"].values())
    (out["logits"].mean() + mtp_loss + out["aux_loss"].sum()).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in gm.parameters())


def test_loop_stores_one_unindexed_module_and_recurrent_core_runs_end_to_end() -> None:
    """Requirement: §9.3 — loop: N has 1 unindexed state_dict entry; recurrent_core runs e2e."""
    torch.manual_seed(302)
    name, expanded, merged = SequentialModelExpander().expand(_tiny_recurrent_spec())
    gm = GraphModule(expanded, level="model", node_path=name, block_defs=merged, attach_hooks=True)
    sd_keys = set(gm.state_dict().keys())
    assert any(k.startswith("prelude.0.") for k in sd_keys)
    assert any(k.startswith("prelude.1.") for k in sd_keys)
    assert any(k.startswith("core.layers.0.") for k in sd_keys)
    assert not any(k.startswith(f"core.{i}.") for i in range(3) for k in sd_keys)
    out = gm(torch.randint(0, 32, (2, 6), dtype=torch.int64))
    assert out["logits"].shape == (2, 6, 32) and out["state"].shape == (2, 6, 16)
    norms = out["state"].norm(p=2.0, dim=-1)
    torch.testing.assert_close(norms, torch.full_like(norms, 1.5), atol=1e-6, rtol=1e-6)
    out["logits"].mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in gm.parameters())


@pytest.mark.parametrize(("yaml_name", "exp_name", "exp_order"), [
    ("deepseek_v4_pro_moe.yaml", "deepseek_v4_pro_moe", _STD_ORDER),
    ("looped_helion_lm.yaml", "looped_helion_lm", _LOOP_ORDER),
    ("looped_helion_lm_adaptive.yaml", "looped_helion_lm_adaptive", _LOOP_ORDER),
    ("example.yaml", "example_lm", _STD_ORDER),
])
def test_repository_sequential_yamls_validate(
    yaml_name: str, exp_name: str, exp_order: list[str]
) -> None:
    """Requirement: §9.3/§9.6 — all 4 sequential model YAMLs and blocks/example.yaml validate."""
    runner = RecipeRunner(CONFIGS_DIR)
    b_defs = runner.load_block_defs()
    assert GraphValidator(b_defs).validate(b_defs["example"], "block", "example") == [
        "attn_norm", "self_attn", "residual",
    ]
    m_name, expanded, merged = SequentialModelExpander().expand(
        runner.load_yaml(CONFIGS_DIR / "models" / yaml_name), b_defs
    )
    assert m_name == exp_name and expanded["outputs"]["aux_loss"]["shape"] == ["L"]
    if exp_order == _LOOP_ORDER:
        assert expanded["outputs"]["core_aux_loss"]["shape"] == [8, 4]
    validator = GraphValidator(merged)
    for blk_name, blk_spec in merged.items():
        validator.validate(blk_spec, level="block", node_path=blk_name)
    assert validator.validate(expanded, level="model", node_path=m_name) == exp_order
