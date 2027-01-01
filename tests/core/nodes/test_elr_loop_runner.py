"""Unit tests for ElrLoopRunner and Section 9 ELR looped graph expansion."""

from pathlib import Path

import pytest
import torch
import yaml

from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.core.nodes.elr_loop_runner import ElrLoopRunner
from helion.core.nodes.graph_module import GraphModule
from helion.core.nodes.sequential_model_expander import SequentialModelExpander


def _tiny_elr_yaml() -> dict[str, object]:
    """Return a tiny Section 9 sequential model spec with loop_mode: elr."""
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


def test_elr_loop_runner_graph_forward_and_zero_init() -> None:
    """GraphModule builds ElrLoopRunner under .core and matches k=1 at zero-init."""
    torch.manual_seed(0)
    _, spec, blocks = SequentialModelExpander().expand(_tiny_elr_yaml())
    model = GraphModule(spec, level="model", block_defs=blocks)
    assert isinstance(model.core, ElrLoopRunner)
    assert hasattr(model.core, "block")
    assert model.max_loops == 4
    assert model.num_loops == 2

    tokens = torch.randint(0, 32, (2, 5))
    model.eval()
    with torch.no_grad():
        out_1 = model(token_ids=tokens, num_loops=1)["logits"]
        out_3 = model(token_ids=tokens, num_loops=3)["logits"]
    torch.testing.assert_close(out_3, out_1)


def test_elr_loop_runner_invalid_num_loops_raises() -> None:
    """num_loops outside [1, max_loops] raises ValueError."""
    _, spec, blocks = SequentialModelExpander().expand(_tiny_elr_yaml())
    model = GraphModule(spec, level="model", block_defs=blocks)
    tokens = torch.randint(0, 32, (1, 4))
    with pytest.raises(ValueError, match="num_loops"):
        model(token_ids=tokens, num_loops=5)


def test_elr_loop_mode_requires_loop_field() -> None:
    """loop_mode: elr without loop raises ConfigSchemaError."""
    raw = _tiny_elr_yaml()
    seq = raw["models"]["tiny_elr"]["sequence"]  # type: ignore[index]
    seq[2].pop("loop")
    with pytest.raises(ConfigSchemaError, match="loop_mode"):
        SequentialModelExpander().expand(raw)


def test_shipped_elr_looped_configs_expand_cleanly() -> None:
    """All 6 dense and 6 MoE ELR hybrid looped model configs expand cleanly at 8K."""
    expander = SequentialModelExpander()
    for name in ("800m", "1b", "2b", "5b", "7b", "8b"):
        dense_raw = yaml.safe_load(
            Path(f"configs/models/helion_{name}_elr_looped.yaml").read_text(encoding="utf-8")
        )
        m_name, spec, blocks = expander.expand(dense_raw)
        assert m_name == f"helion_{name}_elr_looped"
        assert dense_raw["defaults"]["max_seq_len"] == 8192
        assert spec["nodes"]["core"]["loop_mode"] == "elr"
        assert "hybrid_core_unit" in blocks
        assert list(spec["outputs"].keys()) == ["logits"]

        moe_raw = yaml.safe_load(
            Path(f"configs/models/helion_{name}_moe_elr_looped.yaml").read_text(encoding="utf-8")
        )
        moe_name, moe_spec, moe_blocks = expander.expand(moe_raw)
        assert moe_name == f"helion_{name}_moe_elr_looped"
        assert moe_raw["defaults"]["max_seq_len"] == 8192
        assert moe_spec["nodes"]["core"]["loop_mode"] == "elr"
        assert "hybrid_core_unit" in moe_blocks
        assert "s1_a_aux_loss" in moe_spec["outputs"]
        assert "gqa_b_aux_loss" in moe_spec["outputs"]


def test_elr_loop_runner_tbptt_default_and_validation() -> None:
    """ElrLoopRunner defaults truncated_bptt_steps to 2 and validates >= 1 or None."""

    class _TokensLinear(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = torch.nn.Linear(8, 8)

        def forward(self, tokens: torch.Tensor) -> dict[str, torch.Tensor]:
            return {"tokens": self.proj(tokens)}

    block = _TokensLinear()
    runner = ElrLoopRunner(block, model_dim=8, num_loops=2, max_loops=4, d_cond=16)
    assert runner.truncated_bptt_steps is None
    with pytest.raises(ValueError, match="truncated_bptt_steps"):
        ElrLoopRunner(block, model_dim=8, num_loops=2, max_loops=4, truncated_bptt_steps=0)
    tbptt_runner = ElrLoopRunner(
        block, model_dim=8, num_loops=2, max_loops=4, d_cond=16, truncated_bptt_steps=2
    )
    tbptt_runner.train()
    x = torch.randn(1, 3, 8, requires_grad=True)
    out = tbptt_runner(tokens=x, num_loops=4)
    out["tokens"].sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_elr_loop_runner_gradient_checkpointing_matches_uncheckpointed() -> None:
    """Loop-level checkpointing produces identical outputs and gradients."""
    torch.manual_seed(7)
    _, spec, blocks = SequentialModelExpander().expand(_tiny_elr_yaml())
    model = GraphModule(spec, level="model", block_defs=blocks)
    tokens = torch.randint(0, 32, (2, 5))

    model.train()
    model.set_gradient_checkpointing(False, 1)
    out_plain = model(token_ids=tokens, num_loops=4)["logits"]
    out_plain.pow(2).mean().backward()
    grads_plain = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}  # noqa: E501

    model.zero_grad(set_to_none=True)
    model.set_gradient_checkpointing(True, 1)
    out_ckpt = model(token_ids=tokens, num_loops=4)["logits"]
    out_ckpt.pow(2).mean().backward()
    grads_ckpt = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}  # noqa: E501

    torch.testing.assert_close(out_ckpt, out_plain, atol=1e-5, rtol=1e-5)
    assert set(grads_ckpt.keys()) == set(grads_plain.keys())
    for name in grads_plain:
        torch.testing.assert_close(grads_ckpt[name], grads_plain[name], atol=1e-5, rtol=1e-5)


def _build_tiny(**core_overrides: object) -> torch.nn.Module:
    raw = _tiny_elr_yaml()
    raw["models"]["tiny_elr"]["sequence"][2].update(core_overrides)  # type: ignore[index]
    _, spec, blocks = SequentialModelExpander().expand(raw)
    return GraphModule(spec, level="model", block_defs=blocks)


def test_node_graph_entry_shift_is_off_by_default_and_wired_when_on() -> None:
    """entry_shift in the model YAML reaches EntryModulation (and is absent by default)."""
    off = _build_tiny()
    assert not off.core.entry_modulation.use_shift
    assert not any("entry_modulation.shift" in k for k in off.state_dict())
    on = _build_tiny(entry_shift=True)
    assert on.core.entry_modulation.use_shift
    assert "core.entry_modulation.shift.weight" in on.state_dict()
    # zero-init: enabling it keeps k>1 identical to k=1 at initialisation, like the base model
    tokens = torch.randint(0, 32, (2, 5))
    on.eval()
    with torch.no_grad():
        torch.testing.assert_close(
            on(token_ids=tokens, num_loops=3)["logits"], on(token_ids=tokens, num_loops=1)["logits"]
        )


def test_node_graph_loop1_scale_is_wired_and_validated() -> None:
    """loop1_scale reaches EntryModulation; invalid values raise ConfigSchemaError."""
    assert _build_tiny(loop1_scale=1.0).core.entry_modulation.loop1_scale == 1.0
    with pytest.raises(ConfigSchemaError, match="loop1_scale"):
        _build_tiny(loop1_scale=0.0)
    with pytest.raises(ConfigSchemaError, match="entry_shift"):
        _build_tiny(entry_shift="yes")


def test_elr_loop_runner_checkpointing_preserves_aux_loss_and_grads() -> None:
    """Checkpointed loop preserves aux_loss forward value and backward gradients through it."""
    torch.manual_seed(13)

    class _TokensWithAuxBlock(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = torch.nn.Linear(8, 8)
            self.aux_proj = torch.nn.Linear(8, 1)
            self.use_gradient_checkpointing = False

        def forward(self, tokens: torch.Tensor) -> dict[str, torch.Tensor]:
            return {
                "tokens": self.proj(tokens),
                "aux_loss": self.aux_proj(tokens).pow(2).mean(),
            }

    block = _TokensWithAuxBlock()
    runner = ElrLoopRunner(block, model_dim=8, num_loops=2, max_loops=3, d_cond=8)
    x = torch.randn(2, 4, 8)

    runner.train()
    block.use_gradient_checkpointing = False
    out_plain = runner(tokens=x, num_loops=3)
    assert "aux_loss" in out_plain
    (out_plain["tokens"].pow(2).mean() + 0.5 * out_plain["aux_loss"]).backward()
    grads_plain = {
        n: p.grad.detach().clone() for n, p in runner.named_parameters() if p.grad is not None
    }
    assert torch.count_nonzero(grads_plain["block.aux_proj.weight"]) > 0

    runner.zero_grad(set_to_none=True)
    block.use_gradient_checkpointing = True
    out_ckpt = runner(tokens=x, num_loops=3)
    assert "aux_loss" in out_ckpt
    (out_ckpt["tokens"].pow(2).mean() + 0.5 * out_ckpt["aux_loss"]).backward()
    grads_ckpt = {
        n: p.grad.detach().clone() for n, p in runner.named_parameters() if p.grad is not None
    }

    torch.testing.assert_close(out_ckpt["tokens"], out_plain["tokens"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_ckpt["aux_loss"], out_plain["aux_loss"], atol=1e-6, rtol=1e-6)
    assert set(grads_ckpt.keys()) == set(grads_plain.keys())
    for name in grads_plain:
        torch.testing.assert_close(grads_ckpt[name], grads_plain[name], atol=1e-5, rtol=1e-5)


def test_elr_loop_runner_route_replay_eager_and_checkpointed() -> None:
    """Cross-loop route replay calls router once, runs experts k times, scales aux, and resets."""
    from helion.nn.blocks.moe.deepseek_moe import DeepSeekMoE

    class _MoECoreBlock(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.moe = DeepSeekMoE(
                model_dim=16,
                expert_hidden_dim=20,
                num_routed_experts=4,
                top_k=2,
                num_shared_experts=1,
            )
            self.use_gradient_checkpointing = False

        def forward(self, tokens: torch.Tensor) -> dict[str, torch.Tensor]:
            res = self.moe(tokens)
            return {"tokens": res["output"], "seq_aux_loss": res["seq_aux_loss"]}

    torch.manual_seed(99)
    block = _MoECoreBlock()
    runner = ElrLoopRunner(
        block, model_dim=16, num_loops=4, max_loops=4, d_cond=8, low_rank=4, route_replay=True
    )
    with torch.no_grad():
        for p in runner.adaptive_delta.parameters():
            p.normal_(mean=0.0, std=0.1)

    router_calls = 0
    expert_inputs: list[torch.Tensor] = []
    orig_router_fwd = block.moe.router.forward
    orig_shared_fwd = block.moe.shared_experts[0].forward

    def _counting_router(*args: object, **kwargs: object) -> dict[str, torch.Tensor]:
        nonlocal router_calls
        router_calls += 1
        return orig_router_fwd(*args, **kwargs)

    def _recording_shared(x: torch.Tensor) -> torch.Tensor:
        expert_inputs.append(x.detach().clone())
        return orig_shared_fwd(x)

    block.moe.router.forward = _counting_router  # type: ignore[method-assign]
    block.moe.shared_experts[0].forward = _recording_shared  # type: ignore[method-assign]

    x = torch.randn(2, 5, 16)
    runner.train()

    # Baseline loop-1 unscaled aux loss (k=1).
    out_k1 = runner(tokens=x, num_loops=1)
    loop1_aux = out_k1["seq_aux_loss"].detach()

    # Eager k=4 with route_replay=True.
    router_calls = 0
    expert_inputs.clear()
    block.use_gradient_checkpointing = False
    out_eager = runner(tokens=x, num_loops=4)
    assert router_calls == 1
    assert len(expert_inputs) == 4
    assert not torch.allclose(expert_inputs[0], expert_inputs[1])
    torch.testing.assert_close(out_eager["seq_aux_loss"], loop1_aux * 4.0, atol=1e-5, rtol=1e-5)
    assert block.moe._replay_mode == "off"
    assert block.moe._cached_route is None

    (out_eager["tokens"].pow(2).mean() + 0.1 * out_eager["seq_aux_loss"]).backward()
    grads_eager = {
        n: p.grad.detach().clone() for n, p in runner.named_parameters() if p.grad is not None
    }

    # Gradient-checkpointed k=4 with route_replay=True.
    runner.zero_grad(set_to_none=True)
    router_calls = 0
    expert_inputs.clear()
    block.use_gradient_checkpointing = True
    out_ckpt = runner(tokens=x, num_loops=4)
    assert router_calls == 1
    assert block.moe._replay_mode == "off"
    assert block.moe._cached_route is None
    torch.testing.assert_close(out_ckpt["tokens"], out_eager["tokens"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        out_ckpt["seq_aux_loss"], out_eager["seq_aux_loss"], atol=1e-5, rtol=1e-5
    )

    (out_ckpt["tokens"].pow(2).mean() + 0.1 * out_ckpt["seq_aux_loss"]).backward()
    grads_ckpt = {
        n: p.grad.detach().clone() for n, p in runner.named_parameters() if p.grad is not None
    }
    assert set(grads_ckpt.keys()) == set(grads_eager.keys())
    for name in grads_eager:
        torch.testing.assert_close(grads_ckpt[name], grads_eager[name], atol=1e-5, rtol=1e-5)


def test_elr_default_low_rank_256_and_7b_configs_and_route_replay_validation() -> None:
    """Default low_rank is 256, 7B configs set low_rank=256 (+ route_replay on MoE)."""

    class _IdBlock(torch.nn.Module):
        def forward(self, tokens: torch.Tensor) -> dict[str, torch.Tensor]:
            return {"tokens": tokens}

    runner = ElrLoopRunner(_IdBlock(), model_dim=8, num_loops=2)
    assert runner.low_rank == 256

    with pytest.raises(ConfigSchemaError, match="route_replay"):
        ElrLoopRunner.validate_config(
            {"loop_mode": "elr", "route_replay": "yes"}, loop_n=2, path="core"
        )

    dense_7b = yaml.safe_load(
        Path("configs/models/helion_7b/dense_looped_k1_8.yaml").read_text(encoding="utf-8")
    )
    _, dense_spec, _ = SequentialModelExpander().expand(dense_7b)
    assert dense_spec["nodes"]["core"]["low_rank"] == 256

    moe_7b = yaml.safe_load(
        Path("configs/models/helion_7b/moe_e17_looped_k1_8.yaml").read_text(encoding="utf-8")
    )
    _, moe_spec, _ = SequentialModelExpander().expand(moe_7b)
    assert moe_spec["nodes"]["core"]["low_rank"] == 256
    assert moe_spec["nodes"]["core"]["route_replay"] is True


def _make_nonzero_elr_runner(
    *, model_dim: int = 16, d_cond: int = 8, entry_shift: bool = True,
    truncated_bptt_steps: int | None = None, seed: int = 21,
) -> ElrLoopRunner:
    """Build an ElrLoopRunner with non-zero ELR wrapper weights so all grads are active."""
    class _LinearBlock(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = torch.nn.Linear(model_dim, model_dim)
            self.use_gradient_checkpointing = False

        def forward(self, tokens: torch.Tensor) -> dict[str, torch.Tensor]:
            return {"tokens": torch.tanh(self.proj(tokens))}

    torch.manual_seed(seed)
    runner = ElrLoopRunner(
        _LinearBlock(), model_dim=model_dim, num_loops=4, max_loops=4, d_cond=d_cond,
        entry_shift=entry_shift, truncated_bptt_steps=truncated_bptt_steps,
    )
    with torch.no_grad():
        for mod in (runner.entry_modulation, runner.adaptive_delta):
            for p in mod.parameters():
                p.normal_(mean=0.0, std=0.1)
    return runner


@pytest.mark.parametrize("num_loops", [1, 4])
@pytest.mark.parametrize("tbptt", [None, 2])
@pytest.mark.parametrize("use_bf16_autocast", [False, True])
def test_elr_wrapper_checkpointing_matches_uncheckpointed_parity(
    num_loops: int, tbptt: int | None, use_bf16_autocast: bool
) -> None:
    """Checkpointed entry_modulation + adaptive_delta match uncheckpointed outputs and grads."""
    if num_loops == 1 and tbptt is not None:
        return
    runner = _make_nonzero_elr_runner(entry_shift=True, truncated_bptt_steps=tbptt)
    torch.manual_seed(33)
    x_base = torch.randn(2, 6, 16)
    runner.train()

    ctx = (
        torch.autocast("cpu", dtype=torch.bfloat16)
        if use_bf16_autocast
        else torch.autocast("cpu", enabled=False)
    )
    runner.block.use_gradient_checkpointing = False  # type: ignore[assignment]
    x_plain = x_base.clone().requires_grad_(True)
    with ctx:
        out_plain = runner(tokens=x_plain, num_loops=num_loops)["tokens"]
        loss_plain = out_plain.float().pow(2).mean()
    loss_plain.backward()
    grads_plain = {
        n: p.grad.detach().clone() for n, p in runner.named_parameters() if p.grad is not None
    }
    x_grad_plain = x_plain.grad.detach().clone() if x_plain.grad is not None else None

    runner.zero_grad(set_to_none=True)
    runner.block.use_gradient_checkpointing = True  # type: ignore[assignment]
    x_ckpt = x_base.clone().requires_grad_(True)
    with ctx:
        out_ckpt = runner(tokens=x_ckpt, num_loops=num_loops)["tokens"]
        loss_ckpt = out_ckpt.float().pow(2).mean()
    loss_ckpt.backward()
    grads_ckpt = {
        n: p.grad.detach().clone() for n, p in runner.named_parameters() if p.grad is not None
    }
    x_grad_ckpt = x_ckpt.grad.detach().clone() if x_ckpt.grad is not None else None

    tol = 1e-2 if use_bf16_autocast else 1e-5
    torch.testing.assert_close(out_ckpt, out_plain, atol=tol, rtol=tol)
    assert set(grads_ckpt.keys()) == set(grads_plain.keys())
    if num_loops == 4:
        for prefix in ("entry_modulation.", "adaptive_delta.", "loop_conditioner.", "block."):
            matched = [n for n in grads_ckpt if n.startswith(prefix)]
            assert matched, f"Missing grads for {prefix}"
            assert any(grads_ckpt[n].abs().sum().item() > 0.0 for n in matched), prefix
    for name in grads_plain:
        torch.testing.assert_close(grads_ckpt[name], grads_plain[name], atol=tol, rtol=tol)
    assert x_grad_plain is not None and x_grad_ckpt is not None
    torch.testing.assert_close(x_grad_ckpt, x_grad_plain, atol=tol, rtol=tol)


def test_elr_wrapper_checkpointing_reduces_saved_tensor_bytes() -> None:
    """Checkpointing entry_modulation + adaptive_delta discards loop intermediates across k=4."""
    class _IdentityBlock(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.use_gradient_checkpointing = False

        def forward(self, tokens: torch.Tensor) -> dict[str, torch.Tensor]:
            return {"tokens": tokens}

    torch.manual_seed(41)
    runner = ElrLoopRunner(
        _IdentityBlock(), model_dim=32, num_loops=4, max_loops=4, d_cond=16, entry_shift=True
    )
    with torch.no_grad():
        for mod in (runner.entry_modulation, runner.adaptive_delta):
            for p in mod.parameters():
                p.normal_(mean=0.0, std=0.1)
    x = torch.randn(2, 16, 32, requires_grad=True)
    runner.train()

    def _measure_saved_bytes(use_ckpt: bool) -> int:
        runner.zero_grad(set_to_none=True)
        runner.block.use_gradient_checkpointing = use_ckpt  # type: ignore[assignment]
        seen_ids: set[int] = set()
        total_bytes = 0

        def _pack(t: torch.Tensor) -> torch.Tensor:
            nonlocal total_bytes
            key = t.untyped_storage().data_ptr()
            if key not in seen_ids:
                seen_ids.add(key)
                total_bytes += t.numel() * t.element_size()
            return t

        with torch.autograd.graph.saved_tensors_hooks(_pack, lambda t: t):
            out = runner(tokens=x.detach().clone().requires_grad_(True), num_loops=4)["tokens"]
        out.pow(2).mean().backward()
        return total_bytes

    plain_bytes = _measure_saved_bytes(False)
    ckpt_bytes = _measure_saved_bytes(True)
    # Identity block saves nothing itself, so all savings come strictly from discarding
    # entry_modulation (s_tilde, fp32 RMS, normed) and adaptive_delta (beta_raw, beta, delta).
    assert ckpt_bytes < plain_bytes


def test_elr_wrapper_checkpointing_records_exact_loop_diagnostics() -> None:
    """GraphDiagnostics.record_loop_state records k (not 2*k) entries across fwd+bwd."""
    from helion.core.nodes.graph_diagnostics import GraphDiagnostics

    runner = _make_nonzero_elr_runner(entry_shift=True)
    diag = GraphDiagnostics(collect_diagnostics=True)
    runner._diagnostics = diag
    runner.block.use_gradient_checkpointing = True  # type: ignore[assignment]
    runner.train()

    x = torch.randn(2, 6, 16, requires_grad=True)
    out = runner(tokens=x, num_loops=4)["tokens"]
    assert len(diag.loop_act_rms) == 4
    assert len(diag.loop_state_delta_norm) == 4

    out.pow(2).mean().backward()
    assert len(diag.loop_act_rms) == 4
    assert len(diag.loop_state_delta_norm) == 4


def test_end_to_end_elr_looped_mtp_moe_preserves_bf16_residual_under_autocast() -> None:
    """Full ELR looped + elr_looped_moe MTP keeps all residual/MTP boundaries bf16 in autocast."""
    torch.manual_seed(55)
    raw = _tiny_elr_yaml()
    seq = raw["models"]["tiny_elr"]["sequence"]  # type: ignore[index]
    seq[2].update({"entry_shift": True, "use_gradient_checkpointing": True})
    seq.insert(
        5,
        {
            "name": "deepseek_mtp",
            "type": "deepseek_mtp_head",
            "num_heads": 2,
            "num_kv_heads": 2,
            "ffn_hidden_dim": 32,
            "num_offsets": 2,
            "num_layers_per_stage": 2,
            "share_weights": True,
            "use_elr": True,
            "d_cond": 8,
            "low_rank": 4,
            "entry_shift": True,
            "loop_counts": [2, 3],
            "offset_dim": 8,
            "offset_emb_dim": 8,
            "use_moe": True,
            "num_routed_experts": 4,
            "num_shared_experts": 1,
            "top_k": 2,
            "expert_hidden_dim": 16,
            "use_qk_norm": True,
            "use_rope": True,
            "max_seq_len": 16,
            "flash_attention": "off",
            "use_fused_projections": True,
            "inputs": {"hidden_states": "final_norm.tokens", "token_embeddings": "embed.tokens"},
        },
    )
    raw["models"]["tiny_elr"]["outputs"]["mtp_hidden_states"] = {  # type: ignore[index]
        "from": "deepseek_mtp.mtp_hidden_states",
        "shape": ["B", "T", "D"],
        "dtype": "floating",
    }
    _, spec, blocks = SequentialModelExpander().expand(raw)
    model = GraphModule(spec, level="model", block_defs=blocks)
    model.set_gradient_checkpointing(True, every_n_layers=1)
    with torch.no_grad():
        for mod in (
            model.core.entry_modulation,
            model.core.adaptive_delta,
            model.deepseek_mtp.entry_modulation,
            model.deepseek_mtp.adaptive_delta,
        ):
            for p in mod.parameters():
                p.normal_(mean=0.0, std=0.1)
    assert all(p.dtype == torch.float32 for p in model.parameters())

    seen_dtypes: dict[str, torch.dtype] = {}

    def _record_hook(name: str):  # type: ignore[no-untyped-def]
        def _hook(_mod: object, _inp: object, out: object) -> None:
            item = out[0] if isinstance(out, tuple) else out
            t = item["tokens"] if isinstance(item, dict) and "tokens" in item else item
            if isinstance(t, torch.Tensor):
                seen_dtypes[name] = t.dtype

        return _hook

    handles = [
        getattr(model, stage_name).register_forward_hook(_record_hook(stage_name))
        for stage_name in ("embed", "prelude", "core", "coda", "final_norm")
    ]
    model.train()
    tokens = torch.randint(0, 32, (2, 8), dtype=torch.int64)
    try:
        with torch.autocast("cpu", dtype=torch.bfloat16):
            res = model(token_ids=tokens, num_loops=4, return_hidden=True)
            mtp_hidden = res["mtp_hidden_states"]
            aux = model.deepseek_mtp.last_aux_loss
            loss = (
                res["hidden_states"].float().pow(2).mean()
                + sum(h.float().pow(2).mean() for h in mtp_hidden.values())
                + (aux.float() if aux is not None else 0.0)
            )
    finally:
        for h in handles:
            h.remove()

    for stage_name in ("embed", "prelude", "core", "coda", "final_norm"):
        assert seen_dtypes[stage_name] == torch.bfloat16, (stage_name, seen_dtypes)
    assert res["hidden_states"].dtype == torch.bfloat16
    assert sorted(mtp_hidden.keys()) == [2, 3]
    for off, h_mtp in mtp_hidden.items():
        assert h_mtp.dtype == torch.bfloat16, (off, h_mtp.dtype)

    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads
    assert all(g.dtype == torch.float32 and torch.isfinite(g).all() for g in grads)
    assert model.embed.embedding.weight.grad is not None
    assert model.core.adaptive_delta.gamma.grad is not None
    assert model.deepseek_mtp.adaptive_delta.gamma.grad is not None
