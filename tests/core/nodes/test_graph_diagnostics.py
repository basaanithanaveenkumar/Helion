"""Unit tests for GraphDiagnostics collection during GraphModule execution."""

import torch

from helion.core.nodes.graph_diagnostics import GraphDiagnostics


def test_graph_diagnostics_collects_and_resets() -> None:
    """GraphDiagnostics extracts attention, activation, and expert load tensors and resets."""
    diag = GraphDiagnostics()
    attn_weights = torch.rand(2, 4, 5, 5)
    expert_load = torch.tensor([0.5, 0.5])
    diag.record({
        "output": torch.randn(2, 5, 8),
        "weights": attn_weights,
        "attention_logit_max": torch.tensor(3.5),
        "expert_load": expert_load,
    })
    out = diag.to_dict()
    assert len(out["attention_logit_max"]) == 1
    assert len(out["act_rms"]) == 1
    assert len(out["act_max_over_rms"]) == 1
    assert len(out["expert_load"]) == 1
    assert out["last_attention_weights"] is not None
    diag.reset()
    empty = diag.to_dict()
    assert empty["attention_logit_max"] == []
    assert empty["act_rms"] == []
    assert empty["expert_load"] == []
    assert empty["last_attention_weights"] is None


def test_graph_diagnostics_to_dict_returns_non_aliasing_copies() -> None:
    """Spec 2.11: to_dict() returns fresh list copies so mutations/resets do not alias."""
    diag = GraphDiagnostics()
    payload = {
        "output": torch.randn(2, 4, 8),
        "weights": torch.rand(2, 2, 4, 4),
        "attention_logit_max": torch.tensor(2.5),
        "expert_load": torch.tensor([0.5, 0.5]),
    }
    diag.record(payload)
    snap1 = diag.to_dict()
    for key in ("attention_logit_max", "act_rms", "act_max_over_rms", "expert_load"):
        assert snap1[key] is not getattr(diag, key)
        snap1[key].clear()

    diag.record(payload)
    snap2 = diag.to_dict()
    for key in ("attention_logit_max", "act_rms", "act_max_over_rms", "expert_load"):
        assert len(snap2[key]) == 2
        assert snap2[key] is not snap1[key]

    diag.reset()
    for key in ("attention_logit_max", "act_rms", "act_max_over_rms", "expert_load"):
        assert len(snap2[key]) == 2


def test_graph_diagnostics_collect_false_skips_fp32_stats_keeps_expert_load() -> None:
    """Spec 2.11: collect_diagnostics=False skips act_rms/attention_logit_max, keeps expert_load."""
    diag = GraphDiagnostics(collect_diagnostics=False)
    load = torch.tensor([0.75, 0.25])
    diag.record(
        {
            "output": torch.randn(2, 4, 8),
            "weights": torch.rand(2, 2, 4, 4),
            "attention_logit_max": torch.tensor(4.0),
            "expert_load": load,
        }
    )
    out = diag.to_dict()
    assert out["act_rms"] == []
    assert out["act_max_over_rms"] == []
    assert out["attention_logit_max"] == []
    assert out["last_attention_weights"] is None
    assert len(out["expert_load"]) == 1
    torch.testing.assert_close(out["expert_load"][0], load)

    diag.reset()
    assert diag.collect_diagnostics is False
