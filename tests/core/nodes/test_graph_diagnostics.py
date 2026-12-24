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
