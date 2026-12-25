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
