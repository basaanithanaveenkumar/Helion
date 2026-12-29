"""Unit tests for ElrLoopedLM."""

import pytest
import torch

from helion.core.registry import MODELS
from helion.nn.layers.looping.loop_conditioned_sublayer import LoopConditionedSublayer
from helion.nn.layers.normalization.rms_norm import RMSNorm
from helion.nn.models.llm.elr_looped_lm import ElrLoopedLM


def _make_tiny_elr(**overrides: object) -> ElrLoopedLM:
    """Construct a tiny CPU-friendly ElrLoopedLM for fast unit tests."""
    kwargs: dict[str, object] = {
        "vocab_size": 32,
        "model_dim": 16,
        "num_heads": 2,
        "num_kv_heads": 2,
        "ffn_hidden_dim": 32,
        "num_prelude_layers": 1,
        "num_core_layers": 1,
        "num_coda_layers": 1,
        "num_loops": 2,
        "max_loops": 4,
        "d_cond": 8,
        "low_rank": 4,
        "prelude_use_moe": False,
        "core_use_moe": False,
        "coda_use_moe": False,
        "max_seq_len": 16,
    }
    kwargs.update(overrides)
    return ElrLoopedLM(**kwargs)  # type: ignore[arg-type]


def test_elr_looped_lm_registered() -> None:
    """ElrLoopedLM is registered in MODELS under 'elr_looped_lm'."""
    assert "elr_looped_lm" in MODELS
    assert MODELS.get("elr_looped_lm") is ElrLoopedLM


def test_elr_looped_lm_forward_variable_loops() -> None:
    """Forward supports variable num_loops and emits per-loop diagnostics."""
    torch.manual_seed(0)
    model = _make_tiny_elr()
    input_ids = torch.randint(0, 32, (2, 6))

    out1 = model(input_ids, num_loops=1)
    out3 = model(input_ids, num_loops=3)

    assert out1["logits"].shape == (2, 6, 32)
    assert out3["logits"].shape == (2, 6, 32)
    assert float(out1["diagnostics"]["expected_loop_depth"].item()) == 1.0
    assert float(out3["diagnostics"]["expected_loop_depth"].item()) == 3.0
    assert len(out1["diagnostics"]["loop_act_rms"]) == 1
    assert len(out3["diagnostics"]["loop_act_rms"]) == 3
    assert len(out3["diagnostics"]["loop_state_delta_norm"]) == 3
    # At zero-init with pi=0 for i >= 2, loop 2 and 3 leave state unchanged.
    assert out3["diagnostics"]["loop_state_delta_norm"][1].item() == 0.0
    assert out3["diagnostics"]["loop_state_delta_norm"][2].item() == 0.0


def test_elr_looped_lm_invalid_num_loops_raises() -> None:
    """Passing num_loops > max_loops raises ValueError."""
    model = _make_tiny_elr(max_loops=3)
    input_ids = torch.randint(0, 32, (1, 4))
    with pytest.raises(ValueError, match="num_loops"):
        model(input_ids, num_loops=4)


def test_elr_looped_lm_truncated_bptt_and_gradient_checkpointing() -> None:
    """Both truncated_bptt_steps and use_gradient_checkpointing=True support backward."""
    torch.manual_seed(0)
    input_ids = torch.randint(0, 32, (2, 5))

    model_tbptt = _make_tiny_elr(num_loops=3, truncated_bptt_steps=1)
    model_tbptt.train()
    out_tbptt = model_tbptt(input_ids)
    out_tbptt["logits"].sum().backward()
    assert model_tbptt.embedding.weight.grad is not None

    model_ckpt = _make_tiny_elr(num_loops=2, use_gradient_checkpointing=True)
    model_ckpt.train()
    out_ckpt = model_ckpt(input_ids)
    out_ckpt["logits"].sum().backward()
    assert model_ckpt.embedding.weight.grad is not None
    assert model_ckpt.adaptive_delta.gamma.grad is not None


def test_init_preserves_one_loop_at_every_k() -> None:
    """At zero-init, running k in (2, 3, 4) loops matches 1 loop exactly."""
    torch.manual_seed(0)
    model = _make_tiny_elr(max_loops=4, num_loops=1)
    model.eval()
    input_ids = torch.randint(0, 32, (2, 6))

    with torch.no_grad():
        base_logits = model(input_ids, num_loops=1)["logits"]
        for k in (2, 3, 4):
            looped_logits = model(input_ids, num_loops=k)["logits"]
            torch.testing.assert_close(looped_logits, base_logits)


def test_conditioned_sublayer_is_identity_wrapper_at_init() -> None:
    """At init, LoopConditionedSublayer(x, cond, norm, fn) equals x + fn(norm(x))."""
    torch.manual_seed(0)
    sublayer = LoopConditionedSublayer(model_dim=16, d_cond=8, rank=4)
    norm = RMSNorm(16)
    fn = torch.nn.Linear(16, 16, bias=False)
    x = torch.randn(2, 5, 16)
    cond = torch.randn(1, 1, 8)

    actual = sublayer(x, cond, norm, fn)
    expected = x + fn(norm(x))
    torch.testing.assert_close(actual, expected)


def test_gradients_reach_heads_then_adapters() -> None:
    """Gradients reach conditioning/exit heads on step 1 and low-rank adapters on step 2."""
    torch.manual_seed(0)
    model = _make_tiny_elr(num_loops=3, max_loops=4)
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    input_ids = torch.randint(0, 32, (2, 6))

    # Step 1: backward reaches gate, scale, shift, out, and exit_gate heads.
    opt.zero_grad()
    loss_1 = model(input_ids, num_loops=3)["logits"].pow(2).mean()
    loss_1.backward()

    assert model.adaptive_delta.exit_gate.weight.grad is not None
    assert float(model.adaptive_delta.exit_gate.weight.grad.abs().sum().item()) > 0.0
    for block in (*model.shared_block, *model.output_block):
        for cond_layer in (block.attn_cond, block.ffn_cond):
            for head_name in ("gate", "scale", "shift", "out"):
                head_weight = getattr(cond_layer, head_name).weight
                assert head_weight.grad is not None
                assert float(head_weight.grad.abs().sum().item()) > 0.0

    # Step 2: after one SGD step, backward reaches down and up low-rank adapters.
    opt.step()
    opt.zero_grad()
    loss_2 = model(input_ids, num_loops=3)["logits"].pow(2).mean()
    loss_2.backward()

    for block in (*model.shared_block, *model.output_block):
        for cond_layer in (block.attn_cond, block.ffn_cond):
            assert cond_layer.down.weight.grad is not None
            assert float(cond_layer.down.weight.grad.abs().sum().item()) > 0.0
            assert cond_layer.up.weight.grad is not None
            assert float(cond_layer.up.weight.grad.abs().sum().item()) > 0.0


def test_elr_looped_lm_skips_loop_stats_when_diagnostics_off() -> None:
    """collect_diagnostics=False drops loop stats (so the probe is skipped) but keeps logits."""
    torch.manual_seed(0)
    model = _make_tiny_elr().eval()
    ids = torch.randint(0, 32, (1, 8))
    with torch.no_grad():
        on = model(ids, num_loops=2)
        model.collect_diagnostics = False
        off = model(ids, num_loops=2)
    assert len(on["diagnostics"]["loop_act_rms"]) == 2
    assert off["diagnostics"]["loop_act_rms"] == []
    torch.testing.assert_close(off["logits"], on["logits"])
