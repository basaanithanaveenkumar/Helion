"""Unit tests for Section 9.3 GraphModule execution, repeat, MoE+MTP hooks, and checkpointing."""

from typing import Any

import pytest
import torch

import helion.nn.blocks.decoder.decoder_block  # noqa: F401
import helion.nn.blocks.heads.causal_lm_head  # noqa: F401
import helion.nn.blocks.heads.mtp_head  # noqa: F401
import helion.nn.layers.embedding.token_embedding  # noqa: F401
from helion.core.errors.unexpected_input_error import UnexpectedInputError
from helion.core.nodes.graph_module import GraphModule


def _tiny_block_defs() -> dict[str, dict[str, Any]]:
    """Return tiny YAML-style Section 9.3 dense and MoE decoder block definitions."""
    flt_3d = {"shape": ["B", "T", "D"], "dtype": "floating"}
    return {
        "tiny_decoder_block": {
            "inputs": {"tokens": flt_3d},
            "nodes": {
                "block": {
                    "type": "decoder_block", "model_dim": 16, "num_heads": 2,
                    "num_kv_heads": 1, "ffn_hidden_dim": 32, "max_seq_len": 16,
                    "dropout": 0.0, "inputs": {"tokens": "tokens"},
                }
            },
            "outputs": {"tokens": {"from": "block.output", **flt_3d}},
        },
        "tiny_moe_decoder_block": {
            "inputs": {"tokens": flt_3d},
            "nodes": {
                "block": {
                    "type": "decoder_block", "model_dim": 16, "num_heads": 2,
                    "num_kv_heads": 1, "ffn_hidden_dim": 32, "use_moe": True,
                    "num_routed_experts": 4, "num_shared_experts": 1, "top_k": 2,
                    "expert_hidden_dim": 16, "max_seq_len": 16, "dropout": 0.0,
                    "inputs": {"tokens": "tokens"},
                }
            },
            "outputs": {"tokens": {"from": "block.output", **flt_3d}},
        },
    }


def _tiny_model_spec(
    *, repeat: int = 2, share_weights: bool = False, use_moe_and_mtp: bool = False
) -> dict[str, Any]:
    """Return a tiny Section 9.3 model spec using direct_layers, repeat, and optional MoE+MTP."""
    blk_type = "tiny_moe_decoder_block" if use_moe_and_mtp else "tiny_decoder_block"
    nodes: dict[str, Any] = {
        "embedding": {
            "type": "token_embedding", "vocab_size": 32, "model_dim": 16,
            "inputs": {"input_ids": "input_ids"},
        },
        "encoder": {
            "type": blk_type, "repeat": repeat, "share_weights": share_weights,
            "inputs": {"tokens": "embedding.output"},
        },
        "lm_head": {
            "type": "causal_lm_head", "model_dim": 16, "vocab_size": 32,
            "inputs": {"hidden_states": "encoder.tokens"},
        },
    }
    outputs: dict[str, Any] = {
        "logits": {"from": "lm_head.logits", "shape": ["B", "T", "V"], "dtype": "floating"}
    }
    if use_moe_and_mtp:
        nodes["mtp_head"] = {
            "type": "mtp_head", "model_dim": 16, "vocab_size": 32, "num_offsets": 2,
            "inputs": {"hidden_states": "encoder.tokens"},
        }
        outputs["mtp_logits"] = {
            "from": "mtp_head.mtp_logits", "shape": ["B", "T", "V"], "dtype": "floating"
        }
    return {
        "inputs": {"input_ids": {"shape": ["B", "T"], "dtype": "int64"}},
        "direct_layers": ["embedding"],
        "nodes": nodes,
        "outputs": outputs,
    }


def test_graph_module_repeat_weight_sharing_and_positional_or_keyword_forward() -> None:
    """Requirement: §9.3 GraphModule — supports repeat, share_weights, direct_layers, pos/kw."""
    torch.manual_seed(42)
    blocks = _tiny_block_defs()
    unshared = GraphModule(_tiny_model_spec(repeat=2, share_weights=False), block_defs=blocks)
    shared = GraphModule(_tiny_model_spec(repeat=2, share_weights=True), block_defs=blocks)

    assert len(unshared.encoder) == 2 and unshared.encoder[0] is not unshared.encoder[1]
    assert len(shared.encoder) == 2 and shared.encoder[0] is shared.encoder[1]

    ids = torch.randint(0, 32, (2, 6), dtype=torch.int64)
    out_pos, out_kw = unshared(ids), unshared(input_ids=ids)
    assert out_pos["logits"].shape == (2, 6, 32)
    assert torch.equal(out_pos["logits"], out_kw["logits"])
    assert shared(ids)["logits"].shape == (2, 6, 32)


def test_graph_module_moe_and_mtp_head_with_hooks_and_router_bias_updates() -> None:
    """Requirement: §9.3/§9.6 — MoE + MtpHead run under hooks and update router biases."""
    torch.manual_seed(77)
    spec = _tiny_model_spec(repeat=2, share_weights=False, use_moe_and_mtp=True)
    gm = GraphModule(spec, block_defs=_tiny_block_defs(), attach_hooks=True)

    ids = torch.randint(0, 32, (2, 6), dtype=torch.int64)
    out = gm(ids)
    assert out["logits"].shape == (2, 6, 32)
    assert isinstance(out["mtp_logits"], dict) and set(out["mtp_logits"].keys()) == {1, 2}
    for offset_logits in out["mtp_logits"].values():
        assert isinstance(offset_logits, torch.Tensor) and offset_logits.shape == (2, 6, 32)

    before = [buf.clone() for name, buf in gm.named_buffers() if "expert_bias" in name]
    assert len(before) == 2
    loads = [torch.tensor([8.0, 4.0, 0.0, 0.0]), torch.tensor([0.0, 0.0, 6.0, 6.0])]
    gm.update_router_biases(loads, rate=0.05)
    after = [buf for name, buf in gm.named_buffers() if "expert_bias" in name]
    assert all(not torch.equal(b_old, b_new) for b_old, b_new in zip(before, after, strict=True))


def test_graph_module_rejects_excess_or_duplicate_call_inputs() -> None:
    """Requirement: §9.6 GraphModule — excess positional or duplicate pos+kw raises error."""
    gm = GraphModule(_tiny_model_spec(repeat=1), block_defs=_tiny_block_defs())
    ids = torch.randint(0, 32, (2, 4), dtype=torch.int64)

    with pytest.raises(UnexpectedInputError, match="model"):
        gm(ids, ids)
    with pytest.raises(UnexpectedInputError, match="input_ids"):
        gm(ids, input_ids=ids)


def test_graph_module_gradient_checkpointing_matches_plain_gradients() -> None:
    """Requirement: §9.3/§9.6 — use_gradient_checkpointing=True matches False outputs & grads."""
    torch.manual_seed(99)
    blocks = _tiny_block_defs()
    spec = _tiny_model_spec(repeat=2, share_weights=False)
    plain = GraphModule(spec, block_defs=blocks, use_gradient_checkpointing=False)
    ckpt = GraphModule(spec, block_defs=blocks, use_gradient_checkpointing=True)
    ckpt.load_state_dict(plain.state_dict())
    plain.train()
    ckpt.train()

    ids = torch.randint(0, 32, (2, 6), dtype=torch.int64)
    out_plain, out_ckpt = plain(ids)["logits"], ckpt(ids)["logits"]
    torch.testing.assert_close(out_ckpt, out_plain, atol=1e-5, rtol=1e-5)

    out_plain.sum().backward()
    out_ckpt.sum().backward()
    for (name, p_plain), (_, p_ckpt) in zip(
        plain.named_parameters(), ckpt.named_parameters(), strict=True
    ):
        assert p_plain.grad is not None and p_ckpt.grad is not None, f"Missing grad: {name}"
        torch.testing.assert_close(p_ckpt.grad, p_plain.grad, atol=1e-5, rtol=1e-5)
