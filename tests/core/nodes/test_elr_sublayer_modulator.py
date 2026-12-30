"""Unit tests for ElrSublayerModulator core and coda conditioning."""

import torch
import torch.nn as nn

from helion.core.nodes.elr_loop_runner import ElrLoopRunner
from helion.core.nodes.elr_sublayer_modulator import ElrSublayerModulator
from helion.core.nodes.graph_module import GraphModule
from helion.core.nodes.sequential_model_expander import SequentialModelExpander


def _tiny_elr_yaml() -> dict[str, object]:
    """Build a minimal pre-norm ELR sequential spec with prelude, core, and coda."""
    return {
        "defaults": {
            "model_dim": 16,
            "vocab_size": 32,
            "max_seq_len": 16,
            "num_layers": 3,
            "effective_depth": 4,
            "positional_encoding": {"type": "rope", "theta": 10000.0},
        },
        "blocks": {
            "dense_layer": {
                "type": "transformer_layer",
                "operation_order": ["norm", "self_attn", "norm", "ffn"],
                "ops": {
                    "norm": {"type": "rms_norm", "eps": 1e-6},
                    "self_attn": {
                        "type": "grouped_query_attention",
                        "num_heads": 2,
                        "num_kv_heads": 2,
                        "is_causal": True,
                        "qk_norm": {"type": "rms_norm", "eps": 1e-6},
                        "bias": False,
                        "dropout": 0.0,
                    },
                    "ffn": {
                        "type": "swiglu_ffn",
                        "hidden_dim": 32,
                        "bias": False,
                        "dropout": 0.0,
                    },
                },
            },
        },
        "models": {
            "tiny_elr": {
                "inputs": {"token_ids": {"shape": ["B", "T"], "dtype": "int64"}},
                "sequence": [
                    {"name": "embed", "type": "token_embedding_block"},
                    {"name": "prelude", "type": "dense_layer", "stack": 1},
                    {
                        "name": "core",
                        "type": "dense_layer",
                        "loop": 2,
                        "loop_mode": "elr",
                        "max_loops": 4,
                        "d_cond": 8,
                        "low_rank": 4,
                        "use_gradient_checkpointing": True,
                    },
                    {"name": "coda", "type": "dense_layer", "stack": 1},
                    {"name": "final_norm", "type": "output_norm", "eps": 1e-6},
                    {"name": "lm_head", "type": "causal_lm_head", "tie_embeddings": True},
                ],
                "outputs": {
                    "logits": {
                        "from": "lm_head.logits",
                        "shape": ["B", "T", "V"],
                        "dtype": "floating",
                    },
                },
            },
        },
    }


def _assert_nonzero(module: nn.Module, name: str) -> None:
    grad = module.weight.grad
    assert grad is not None and grad.abs().sum().item() > 0.0, f"{name} had zero/None grad"


def test_elr_sublayer_and_coda_attached_without_prelude() -> None:
    """Core and coda carry ElrSublayerModulator; prelude does not."""
    _, spec, blocks = SequentialModelExpander().expand(_tiny_elr_yaml())
    model = GraphModule(spec, level="model", block_defs=blocks)
    assert isinstance(model.core, ElrLoopRunner)
    assert not ElrSublayerModulator.is_modulated(model.prelude)
    assert ElrSublayerModulator.is_modulated(model.core.block)
    assert ElrSublayerModulator.is_modulated(model.coda)


def test_elr_two_step_gradient_flow_with_checkpointing() -> None:
    """Step 1 & step 2 backward populate conditioning, adapter, and exit_gate grads."""
    torch.manual_seed(0)
    _, spec, blocks = SequentialModelExpander().expand(_tiny_elr_yaml())
    model = GraphModule(spec, level="model", block_defs=blocks)
    tokens = torch.randint(0, 32, (2, 5))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)

    # Init check: k=1 matches k=4 exactly.
    model.eval()
    with torch.no_grad():
        out_1 = model(token_ids=tokens, num_loops=1)["logits"]
        out_4 = model(token_ids=tokens, num_loops=4)["logits"]
    assert (out_1 - out_4).abs().max().item() == 0.0

    # Step 1 backward (k=2, training + gradient checkpointing).
    model.train()
    opt.zero_grad()
    loss = model(token_ids=tokens, num_loops=2)["logits"].pow(2).mean()
    loss.backward()
    core_sub = next(iter(model.core.block.elr_modulator.sublayers.values()))
    coda_sub = next(iter(model.coda.elr_modulator.sublayers.values()))
    _assert_nonzero(model.core.adaptive_delta.exit_gate, "exit_gate")
    for label, sub in (("core", core_sub), ("coda", coda_sub)):
        for head in ("scale", "shift", "out", "gate"):
            _assert_nonzero(getattr(sub, head), f"{label}.{head}")

    # Step 2 backward after one AdamW step.
    opt.step()
    opt.zero_grad()
    loss2 = model(token_ids=tokens, num_loops=2)["logits"].pow(2).mean()
    loss2.backward()
    for label, sub in (("core", core_sub), ("coda", coda_sub)):
        for head in ("down", "up"):
            _assert_nonzero(getattr(sub, head), f"{label}.{head}")
    assert any(
        p.grad is not None and p.grad.abs().sum().item() > 0.0
        for p in model.core.loop_conditioner.parameters()
    )
    assert any(
        p.grad is not None and p.grad.abs().sum().item() > 0.0
        for p in model.core.entry_modulation.parameters()
    )


def test_run_triple_preserves_mapping_aux_outputs() -> None:
    """run_triple returns conditioned residual and preserves extra dict ports."""
    triples = {"norm_0": ("ffn_1", "res_1")}
    mod = ElrSublayerModulator(triples, model_dim=8, d_cond=4, low_rank=2)
    x = torch.randn(2, 3, 8)
    cond = torch.randn(1, 1, 4)
    norm = nn.LayerNorm(8)
    aux = torch.tensor(0.25)

    out, raw = mod.run_triple(
        "ffn_1", x, cond, norm, lambda h: {"output": h * 2.0, "seq_aux_loss": aux}
    )
    assert isinstance(raw, dict)
    assert raw["seq_aux_loss"] is aux
    torch.testing.assert_close(out, x + norm(x) * 2.0)


def _assert_finite_nonzero_param(param: torch.nn.Parameter, name: str) -> None:
    grad = param.grad
    assert grad is not None, f"{name} had None grad"
    assert torch.isfinite(grad).all(), f"{name} had non-finite grad"
    assert grad.abs().sum().item() > 0.0, f"{name} had zero grad"


def _has_finite_nonzero_grad(module: nn.Module) -> bool:
    return any(
        p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum().item() > 0.0
        for p in module.parameters()
    )


def test_symmetric_gwl_elr_conditioning_and_adaptive_delta_end_to_end() -> None:
    """Tiny CPU 14+28+14 symmetric G/W/L ELR model: counts, step-0 id, grads, k-distinction."""
    from pathlib import Path

    import yaml

    raw = yaml.safe_load(
        Path("configs/models/helion_7b/dense_looped_k1_8.yaml").read_text(encoding="utf-8")
    )
    raw["defaults"]["model_dim"] = 32
    raw["defaults"]["vocab_size"] = 64
    raw["defaults"]["max_seq_len"] = 32
    swa_1024 = raw["blocks"]["swa_1024_dense"]["ops"]
    swa_1024["self_attn"]["num_heads"] = 4
    swa_1024["self_attn"]["num_kv_heads"] = 2
    swa_1024["self_attn"]["window_size"] = 16
    swa_1024["ffn"]["hidden_dim"] = 64
    raw["blocks"]["swa_2048_dense"]["overrides"]["ops.self_attn.window_size"] = 32
    gqa_attn = raw["blocks"]["gqa_dense"]["overrides"]["ops.self_attn"]
    gqa_attn["num_heads"] = 4
    gqa_attn["num_kv_heads"] = 2
    for step in raw["models"]["helion_7b_dense_looped_k1_8"]["sequence"]:
        if step["name"] == "core":
            step["d_cond"] = 16
            step["low_rank"] = 4
            step["max_loops"] = 8
            step["entry_shift"] = True
            step["use_gradient_checkpointing"] = False

    torch.manual_seed(0)
    _, spec, blocks = SequentialModelExpander().expand(raw)
    model = GraphModule(spec, level="model", block_defs=blocks)

    # (a) Exact ElrSublayerModulator counts: 0 / 28 / 14.
    assert isinstance(model.core, ElrLoopRunner)
    counts = tuple(
        sum(1 for m in stage.modules() if isinstance(m, ElrSublayerModulator))
        for stage in (model.prelude, model.core.block, model.coda)
    )
    assert counts == (0, 28, 14)

    # (b) Step-0 zero-init identity across k=1, 4, 8.
    tokens = torch.randint(0, 64, (2, 8))
    model.eval()
    with torch.no_grad():
        logits_k1 = model(token_ids=tokens, num_loops=1)["logits"]
        logits_k4 = model(token_ids=tokens, num_loops=4)["logits"]
        logits_k8 = model(token_ids=tokens, num_loops=8)["logits"]
    torch.testing.assert_close(logits_k1, logits_k4, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(logits_k1, logits_k8, atol=1e-5, rtol=1e-5)

    # (c) Perturb zero-init gates so all downstream grads flow cleanly at k=4.
    core_mods = [m for m in model.core.block.modules() if isinstance(m, ElrSublayerModulator)]
    coda_mods = [m for m in model.coda.modules() if isinstance(m, ElrSublayerModulator)]
    with torch.no_grad():
        model.core.adaptive_delta.exit_gate.weight.fill_(0.1)
        model.core.entry_modulation.scale.weight.fill_(0.1)
        model.core.entry_modulation.shift.weight.fill_(0.1)
        model.core.entry_modulation.reinject.weight.fill_(0.1)
        next(iter(core_mods[0].sublayers.values())).scale.weight.fill_(0.1)

    model.train()
    model.zero_grad()
    loss = model(token_ids=tokens, num_loops=4)["logits"].pow(2).mean()
    loss.backward()

    assert _has_finite_nonzero_grad(model.core.loop_conditioner)
    _assert_finite_nonzero_param(model.core.entry_modulation.scale.weight, "entry.scale")
    _assert_finite_nonzero_param(model.core.entry_modulation.shift.weight, "entry.shift")
    _assert_finite_nonzero_param(model.core.entry_modulation.reinject.weight, "entry.reinject")
    _assert_finite_nonzero_param(model.core.adaptive_delta.w_beta.weight, "adaptive.w_beta")
    _assert_finite_nonzero_param(model.core.adaptive_delta.gamma, "adaptive.gamma")
    _assert_finite_nonzero_param(model.core.adaptive_delta.exit_gate.weight, "adaptive.exit_gate")
    assert any(_has_finite_nonzero_grad(m) for m in core_mods)
    assert any(_has_finite_nonzero_grad(m) for m in coda_mods)

    # (d) Perturbed model produces pairwise distinct logits for k in (1, 2, 4, 8).
    model.eval()
    with torch.no_grad():
        outputs = {k: model(token_ids=tokens, num_loops=k)["logits"] for k in (1, 2, 4, 8)}
    ks = (1, 2, 4, 8)
    for i, k_a in enumerate(ks):
        for k_b in ks[i + 1 :]:
            assert not torch.allclose(outputs[k_a], outputs[k_b], atol=1e-5, rtol=1e-5), (
                f"Expected distinct logits for k={k_a} vs k={k_b}"
            )
