"""Unit tests for LoopedCore shared-weight recurrent Transformer block."""

from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from helion.core.nodes.graph_module import GraphModule
from helion.core.registry import BLOCKS
from helion.evaluation.gradient_flow_probe import GradientFlowProbe
from helion.nn.blocks.looping.looped_core import LoopedCore

CONFIGS_DIR = Path(__file__).resolve().parents[4] / "configs"


def _core_kwargs(**overrides: Any) -> dict[str, Any]:
    """Return small deterministic CPU hyperparameters for LoopedCore tests."""
    cfg: dict[str, Any] = {
        "model_dim": 16, "num_heads": 4, "num_kv_heads": 2, "ffn_hidden_dim": 32,
        "num_core_layers": 2, "num_loops": 4, "use_moe": False, "num_routed_experts": 4,
        "num_shared_experts": 1, "top_k": 2, "expert_hidden_dim": 16,
        "max_seq_len": 16, "dropout": 0.0,
    }
    cfg.update(overrides)
    return cfg


def test_looped_core_registry_ports_and_shared_weight_count() -> None:
    """LoopedCore is registered in BLOCKS, declares ports, and shares core_layers across loops."""
    assert "looped_core" in BLOCKS
    assert BLOCKS.get("looped_core") is LoopedCore
    port_in = [p.name for p in LoopedCore.input_ports]
    port_out = [p.name for p in LoopedCore.output_ports]
    assert port_in == ["tokens", "attention_mask"]
    assert port_out == ["output", "halting_probs", "expected_loops", "moe_aux_loss"]

    core_k2 = LoopedCore(**_core_kwargs(num_loops=2, use_loop_step_embedding=False))
    core_k8 = LoopedCore(**_core_kwargs(num_loops=8, use_loop_step_embedding=False))
    assert sum(p.numel() for p in core_k2.parameters()) == sum(
        p.numel() for p in core_k8.parameters()
    )


def test_loop_l2_norm_default_unit_norm_vs_disabled() -> None:
    """use_loop_l2_norm=True outputs unit L2 vectors; False leaves norms unconstrained."""
    torch.manual_seed(741)
    tokens = torch.randn(2, 5, 16) * 4.0
    normed_core = LoopedCore(**_core_kwargs(use_loop_l2_norm=True))
    unnormed_core = LoopedCore(**_core_kwargs(use_loop_l2_norm=False))
    normed_core.eval()
    unnormed_core.eval()

    norms_on = normed_core(tokens)["output"].norm(p=2.0, dim=-1)
    norms_off = unnormed_core(tokens)["output"].norm(p=2.0, dim=-1)
    # Post-loop L2Norm enforces ||h||_2 = 1.0 up to fp32 precision (~1e-5).
    torch.testing.assert_close(norms_on, torch.ones_like(norms_on), atol=1e-5, rtol=1e-5)
    assert not torch.allclose(norms_off, torch.ones_like(norms_off), atol=1e-2)


@pytest.mark.parametrize("mode", ["add", "linear", "gated"])
def test_all_injection_modes_forward_and_backward(mode: str) -> None:
    """All three injection_mode options ('add', 'linear', 'gated') run end-to-end."""
    torch.manual_seed(742)
    core = LoopedCore(**_core_kwargs(injection_mode=mode, num_loops=3))
    tokens = torch.randn(2, 4, 16, requires_grad=True)
    res = core(tokens)
    assert res["output"].shape == (2, 4, 16) and torch.isfinite(res["output"]).all()
    res["output"].pow(2).mean().backward()
    assert tokens.grad is not None and tokens.grad.abs().sum() > 0.0


def test_truncated_bptt_flows_grads_and_differs_from_full_bptt() -> None:
    """truncated_bptt_steps=2 with num_loops=4 flows grads and differs from full BPTT."""
    torch.manual_seed(743)
    tbptt_core = LoopedCore(**_core_kwargs(num_loops=4, truncated_bptt_steps=2))
    full_core = LoopedCore(**_core_kwargs(num_loops=4, truncated_bptt_steps=None))
    full_core.load_state_dict(tbptt_core.state_dict())
    tbptt_core.train()
    full_core.train()

    base_x = torch.randn(2, 5, 16)
    x_tbptt = base_x.clone().requires_grad_(True)
    x_full = base_x.clone().requires_grad_(True)
    weights = torch.linspace(-1.0, 1.0, 2 * 5 * 16).view(2, 5, 16)

    out_tbptt, out_full = tbptt_core(x_tbptt)["output"], full_core(x_full)["output"]
    # Forward values must match identically; only the backward horizon is truncated.
    torch.testing.assert_close(out_tbptt, out_full, atol=1e-6, rtol=1e-6)
    (out_tbptt * weights).sum().backward()
    (out_full * weights).sum().backward()

    assert x_tbptt.grad is not None and x_tbptt.grad.norm().item() > 0.0
    assert x_full.grad is not None and x_full.grad.norm().item() > 0.0
    tbptt_params = tbptt_core.core_layers.parameters()
    full_params = full_core.core_layers.parameters()
    core_grad_tbptt = sum(p.grad.norm().item() for p in tbptt_params if p.grad is not None)
    core_grad_full = sum(p.grad.norm().item() for p in full_params if p.grad is not None)
    assert core_grad_tbptt > 0.0
    assert abs(core_grad_tbptt - core_grad_full) > 1e-5
    assert abs(x_tbptt.grad.norm().item() - x_full.grad.norm().item()) > 1e-5


def test_adaptive_halting_output_contract_and_moe_expert_load_averaging() -> None:
    """Forward returns only declared ports; last_diagnostics stores MoE loads; halting sums to 1."""
    torch.manual_seed(744)
    tokens = torch.randn(2, 6, 16)
    fixed = LoopedCore(**_core_kwargs(num_loops=4, use_adaptive_halting=False, use_moe=True))
    fixed.eval()
    fixed_out = fixed(tokens)
    assert set(fixed_out) == {"output", "halting_probs", "expected_loops", "moe_aux_loss"}
    assert fixed_out["halting_probs"] is None
    assert fixed_out["expected_loops"].item() == pytest.approx(4.0, abs=1e-6)
    loads = fixed.last_diagnostics["expert_load"]
    assert len(loads) == 2
    for layer_load in loads:
        assert layer_load.shape == (4,)
        assert layer_load.sum().item() == pytest.approx(1.0, abs=1e-5)

    adaptive = LoopedCore(**_core_kwargs(num_loops=4, use_adaptive_halting=True, use_moe=False))
    adaptive.eval()
    adapt_out = adaptive(tokens)
    probs = adapt_out["halting_probs"]
    assert probs is not None and probs.shape == (2, 6, 4) and (probs >= 0.0).all()
    torch.testing.assert_close(probs.sum(dim=-1), torch.ones(2, 6), atol=1e-6, rtol=1e-6)
    assert 1.0 <= float(adapt_out["expected_loops"].item()) <= 4.0


def test_graph_module_hooks_accept_looped_core_block_yaml() -> None:
    """GraphModule(attach_hooks=True) runs looped_core_block.yaml without OutputContractError."""
    torch.manual_seed(745)
    block_yaml = CONFIGS_DIR / "blocks" / "looped_core_block.yaml"
    spec = yaml.safe_load(block_yaml.read_text(encoding="utf-8"))
    spec["nodes"]["block"].update(
        {
            "model_dim": 16, "num_heads": 4, "num_kv_heads": 2, "ffn_hidden_dim": 32,
            "num_core_layers": 1, "num_loops": 2, "num_routed_experts": 4,
            "top_k": 2, "max_seq_len": 16,
        }
    )
    graph_mod = GraphModule(spec, level="block", node_path="looped_core_block", attach_hooks=True)
    graph_mod.eval()
    out = graph_mod(tokens=torch.randn(2, 5, 16))
    assert set(out) == {"tokens"} and out["tokens"].shape == (2, 5, 16)


@pytest.mark.parametrize(("num_loops", "tbptt"), [(1, 4), (3, 1)])
def test_adaptive_halting_last_only_grad_keeps_halting_gate_connected(
    num_loops: int, tbptt: int
) -> None:
    """Adaptive halting with num_loops=1 or TBPTT=1 keeps halting_gate grad-healthy."""
    torch.manual_seed(746)
    core = LoopedCore(
        **_core_kwargs(
            num_loops=num_loops,
            truncated_bptt_steps=tbptt,
            use_adaptive_halting=True,
            use_moe=False,
        )
    )
    core.train()
    out = core(torch.randn(2, 4, 16, requires_grad=True))
    out["output"].sum().backward()
    assert GradientFlowProbe(strict=True).inspect(core)["is_healthy"] is True


def test_gradient_checkpointing_matches_outputs_and_gradients_and_validates_args() -> None:
    """use_gradient_checkpointing=True matches False outputs and gradients; bad args raise."""
    torch.manual_seed(747)
    base_kw = _core_kwargs(num_loops=3, truncated_bptt_steps=2)
    plain = LoopedCore(**base_kw, use_gradient_checkpointing=False)
    ckpt = LoopedCore(**base_kw, use_gradient_checkpointing=True)
    ckpt.load_state_dict(plain.state_dict())
    plain.train()
    ckpt.train()

    base_x = torch.randn(2, 4, 16)
    x_plain, x_ckpt = base_x.clone().requires_grad_(True), base_x.clone().requires_grad_(True)
    out_p, out_c = plain(x_plain)["output"], ckpt(x_ckpt)["output"]
    torch.testing.assert_close(out_c, out_p, atol=1e-5, rtol=1e-5)
    out_p.sum().backward()
    out_c.sum().backward()
    assert x_plain.grad is not None and x_ckpt.grad is not None
    torch.testing.assert_close(x_ckpt.grad, x_plain.grad, atol=1e-5, rtol=1e-5)
    paired = zip(plain.named_parameters(), ckpt.named_parameters(), strict=True)
    for (name, p_a), (_, p_b) in paired:
        assert (p_a.grad is None) == (p_b.grad is None), f"Grad mismatch on {name}"
        if p_a.grad is not None and p_b.grad is not None:
            torch.testing.assert_close(p_b.grad, p_a.grad, atol=1e-5, rtol=1e-5)

    with pytest.raises(ValueError):
        LoopedCore(**_core_kwargs(num_loops=0))
    with pytest.raises(ValueError):
        LoopedCore(**_core_kwargs(truncated_bptt_steps=0))
