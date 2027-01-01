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


def test_graph_module_shares_rope_across_sliding_window_attention_layers() -> None:
    """GraphModule shares one RotaryEmbedding across sliding_window_attention layers."""
    import helion.nn.layers.attention.sliding_window_attention  # noqa: F401

    flt_3d = {"shape": ["B", "T", "D"], "dtype": "floating"}
    spec: dict[str, Any] = {
        "inputs": {"tokens": flt_3d},
        "nodes": {
            "swa_a": {
                "type": "sliding_window_attention",
                "model_dim": 16,
                "num_heads": 2,
                "num_kv_heads": 2,
                "window_size": 4,
                "use_rope": True,
                "max_seq_len": 16,
                "rope_base": 10000.0,
                "inputs": {"tokens": "tokens"},
            },
            "swa_b": {
                "type": "sliding_window_attention",
                "model_dim": 16,
                "num_heads": 2,
                "num_kv_heads": 2,
                "window_size": 4,
                "use_rope": True,
                "max_seq_len": 16,
                "rope_base": 10000.0,
                "inputs": {"tokens": "swa_a.output"},
            },
        },
        "outputs": {"tokens": {"from": "swa_b.output", **flt_3d}},
    }
    gm = GraphModule(spec, level="block")
    assert gm.swa_a.rope is not None
    assert gm.swa_a.rope is gm.swa_b.rope


def test_graph_module_return_hidden_skips_lm_head_and_preserves_other_outputs() -> None:
    """return_hidden=True skips lm_head, applies lm_head.final_norm, and keeps extra outputs."""
    torch.manual_seed(55)
    spec = _tiny_model_spec(repeat=1, share_weights=False, use_moe_and_mtp=False)
    spec["outputs"]["encoder_tokens"] = {
        "from": "encoder.tokens",
        "shape": ["B", "T", "D"],
        "dtype": "floating",
    }
    gm = GraphModule(spec, block_defs=_tiny_block_defs())
    gm.eval()

    ids = torch.randint(0, 32, (2, 5), dtype=torch.int64)
    with torch.no_grad():
        full_out = gm(ids)
        hidden_out = gm(ids, return_hidden=True)

    assert "hidden_states" in hidden_out
    assert "logits" not in hidden_out
    assert "encoder_tokens" in hidden_out
    torch.testing.assert_close(hidden_out["encoder_tokens"], full_out["encoder_tokens"])
    reconstructed = hidden_out["hidden_states"] @ gm.lm_head.weight.T
    torch.testing.assert_close(reconstructed, full_out["logits"], atol=1e-5, rtol=1e-5)


def test_step_runner_fused_linear_ce_matches_unfused_on_tiny_elr_graph_module() -> None:
    """StepRunner with fused_linear_ce=True matches fused_linear_ce=False on a tiny ELR model."""
    from helion.core.nodes.sequential_model_expander import SequentialModelExpander
    from helion.training.engine.step_runner import StepRunner
    from helion.training.engine.train_config import TrainConfig
    from helion.training.schedules.warmup_cosine import WarmupCosine

    raw: dict[str, Any] = {
        "defaults": {
            "model_dim": 16,
            "vocab_size": 32,
            "max_seq_len": 16,
            "num_layers": 1,
            "effective_depth": 2,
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
                    {
                        "name": "core",
                        "type": "dense_layer",
                        "loop": 2,
                        "loop_mode": "elr",
                        "max_loops": 2,
                        "d_cond": 8,
                    },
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
    _, spec, blocks = SequentialModelExpander().expand(raw)
    torch.manual_seed(123)
    model_unfused = GraphModule(spec, level="model", block_defs=blocks)
    model_fused = GraphModule(spec, level="model", block_defs=blocks)
    model_fused.load_state_dict(model_unfused.state_dict())

    device = torch.device("cpu")
    batch = {
        "input_ids": torch.randint(0, 32, (2, 6), dtype=torch.int64),
        "labels": torch.randint(0, 32, (2, 6), dtype=torch.int64),
    }

    def _run_micro(model: GraphModule, *, fused: bool) -> tuple[float, dict[str, torch.Tensor]]:
        cfg = TrainConfig(
            precision="fp32",
            fused_linear_ce=fused,
            z_loss_coeff=0.0,
            moe_aux_coeff=0.0,
            ponder_loss_coeff=0.0,
            max_steps=4,
            grad_accum_steps=1,
            use_mixed_depth_loops=False,
        )
        opt = torch.optim.SGD(model.parameters(), lr=1e-2)
        sched = WarmupCosine(base_lr=1e-2, total_steps=4, warmup_steps=1, min_lr_ratio=0.1)
        runner = StepRunner(
            cfg, model, opt, sched, device, domain_names={0: "test"},
            num_params=sum(p.numel() for p in model.parameters()),
        )
        model.train()
        model.zero_grad(set_to_none=True)
        res = runner._micro_step(batch, micro_weight=1.0, num_loops=2)
        grads = {
            n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None
        }
        return float(res["total_loss"]), grads

    loss_unfused, grads_unfused = _run_micro(model_unfused, fused=False)
    loss_fused, grads_fused = _run_micro(model_fused, fused=True)

    assert abs(loss_fused - loss_unfused) <= 1e-5
    assert set(grads_fused.keys()) == set(grads_unfused.keys())
    for name in grads_unfused:
        torch.testing.assert_close(grads_fused[name], grads_unfused[name], atol=1e-5, rtol=1e-5)


def test_graph_module_detach_port_hooks_removes_all_and_is_idempotent() -> None:
    """detach_port_hooks() removes all pre/post hooks, is idempotent, and preserves output."""
    torch.manual_seed(11)
    spec = _tiny_model_spec(repeat=2, share_weights=False, use_moe_and_mtp=False)
    gm = GraphModule(spec, block_defs=_tiny_block_defs(), attach_hooks=True)
    gm.eval()

    ids = torch.randint(0, 32, (2, 6), dtype=torch.int64)
    with torch.no_grad():
        out_before = gm(ids)["logits"]

    removed_first = gm.detach_port_hooks()
    assert removed_first > 0
    for mod in gm.modules():
        assert len(mod._forward_pre_hooks) == 0
        assert len(mod._forward_hooks) == 0

    removed_second = gm.detach_port_hooks()
    assert removed_second == 0

    with torch.no_grad():
        out_after = gm(ids)["logits"]
    torch.testing.assert_close(out_after, out_before)


def test_trainer_keeps_port_hooks_during_step_1_and_detaches_after_step_1(tmp_path) -> None:
    """Trainer validates step 1 with hooks active, then detaches all port hooks after step 1."""
    from torch.utils.data import DataLoader, Dataset

    from helion.training.engine.train_config import TrainConfig
    from helion.training.engine.trainer import Trainer

    class _TinyDataset(Dataset):
        def __len__(self) -> int:
            return 4

        def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
            return {
                "input_ids": torch.randint(0, 32, (6,), dtype=torch.int64),
                "labels": torch.randint(0, 32, (6,), dtype=torch.int64),
            }

    torch.manual_seed(19)
    gm = GraphModule(_tiny_model_spec(repeat=1), block_defs=_tiny_block_defs(), attach_hooks=True)
    hook_counts_per_forward: list[int] = []
    orig_forward = gm.forward

    def _spy_forward(*args: Any, **kwargs: Any) -> Any:
        total_hooks = sum(
            len(m._forward_pre_hooks) + len(m._forward_hooks) for m in gm.modules()
        )
        hook_counts_per_forward.append(total_hooks)
        return orig_forward(*args, **kwargs)

    gm.forward = _spy_forward  # type: ignore[method-assign]

    cfg = TrainConfig(
        precision="fp32",
        max_steps=2,
        grad_accum_steps=1,
        eval_every_steps=100,
        save_every_steps=100,
        output_dir=str(tmp_path / "run_out"),
        hf_sync={"enabled": False},
    )
    loader = DataLoader(_TinyDataset(), batch_size=2)
    loader.last_wait_seconds = 0.0  # type: ignore[attr-defined]
    loader.state_dict = lambda: {}  # type: ignore[attr-defined]
    trainer = Trainer(cfg, gm, loader, device="cpu")
    trainer.train()

    assert len(hook_counts_per_forward) >= 2
    assert hook_counts_per_forward[0] >= 8
    assert hook_counts_per_forward[1] < hook_counts_per_forward[0]
    assert gm.detach_port_hooks() == 0


def test_graph_module_collect_diagnostics_false_preserves_expert_load() -> None:
    """Spec 2.11: GraphModule.collect_diagnostics=False skips act_rms while keeping expert_load."""
    torch.manual_seed(81)
    spec = _tiny_model_spec(repeat=2, share_weights=False, use_moe_and_mtp=True)
    gm = GraphModule(spec, block_defs=_tiny_block_defs(), attach_hooks=False)
    ids = torch.randint(0, 32, (2, 6), dtype=torch.int64)

    gm.collect_diagnostics = False
    assert gm.collect_diagnostics is False
    gm(ids)
    assert gm.last_diagnostics["act_rms"] == []
    assert gm.last_diagnostics["act_max_over_rms"] == []
    assert gm.last_diagnostics["attention_logit_max"] == []
    assert len(gm.last_diagnostics["expert_load"]) == 2


def test_graph_module_checkpoint_backward_does_not_double_record_diagnostics() -> None:
    """Spec 2.11: checkpointed backward recomputation never double-records GraphDiagnostics."""
    from helion.core.nodes.sequential_model_expander import SequentialModelExpander

    torch.manual_seed(83)
    blocks = _tiny_block_defs()
    spec = _tiny_model_spec(repeat=2, share_weights=False, use_moe_and_mtp=True)
    plain = GraphModule(
        spec, block_defs=blocks, attach_hooks=False, use_gradient_checkpointing=False
    )
    ckpt = GraphModule(spec, block_defs=blocks, attach_hooks=False, use_gradient_checkpointing=True)
    ckpt.load_state_dict(plain.state_dict())
    plain.train()
    ckpt.train()

    ids = torch.randint(0, 32, (2, 6), dtype=torch.int64)
    plain(ids)["logits"].sum().backward()
    out_ckpt = ckpt(ids)
    fwd_act_len = len(ckpt.diagnostics.act_rms)
    fwd_load_len = len(ckpt.diagnostics.expert_load)
    assert fwd_act_len == len(plain.diagnostics.act_rms) > 0
    assert fwd_load_len == len(plain.diagnostics.expert_load) == 2

    out_ckpt["logits"].sum().backward()
    assert len(ckpt.diagnostics.act_rms) == fwd_act_len
    assert len(ckpt.diagnostics.act_max_over_rms) == fwd_act_len
    assert len(ckpt.diagnostics.expert_load) == fwd_load_len

    # Also verify SegmentCheckpointer backward recomputation does not double-record diagnostics.
    io = {"shape": ["B", "T", "D"], "dtype": "floating"}
    raw: dict[str, Any] = {
        "defaults": {
            "model_dim": 16,
            "vocab_size": 32,
            "max_seq_len": 16,
            "num_layers": 2,
            "effective_depth": 2,
            "positional_encoding": {"type": "rope", "theta": 10000.0},
        },
        "blocks": {
            "layer": {
                "type": "transformer_layer",
                "operation_order": ["norm", "self_attn", "norm", "ffn"],
                "ops": {
                    "norm": {"type": "rms_norm", "eps": 1e-6},
                    "self_attn": {
                        "type": "grouped_query_attention",
                        "num_heads": 2,
                        "num_kv_heads": 2,
                        "is_causal": True,
                        "bias": False,
                        "dropout": 0.0,
                    },
                    "ffn": {"type": "swiglu_ffn", "hidden_dim": 32, "bias": False, "dropout": 0.0},
                },
            },
            "stage": {
                "inputs": {"tokens": io},
                "sequence": [{"name": "layers", "type": "layer", "stack": 2}],
                "outputs": {"tokens": {"from": "layers.tokens", **io}},
            },
        },
        "models": {
            "tiny_stage": {
                "inputs": {"token_ids": {"shape": ["B", "T"], "dtype": "int64"}},
                "sequence": [
                    {"name": "embed", "type": "token_embedding_block"},
                    {"name": "prelude", "type": "stage"},
                    {"name": "final_norm", "type": "output_norm", "eps": 1e-6},
                    {"name": "lm_head", "type": "causal_lm_head", "tie_embeddings": False},
                ],
                "outputs": {
                    "logits": {
                        "from": "lm_head.logits",
                        "shape": ["B", "T", "V"],
                        "dtype": "floating",
                    }
                },
            }
        },
    }
    _, seg_spec, seg_blocks = SequentialModelExpander().expand(raw)
    seg_plain = GraphModule(seg_spec, level="model", block_defs=seg_blocks, attach_hooks=False)
    seg_ckpt = GraphModule(seg_spec, level="model", block_defs=seg_blocks, attach_hooks=False)
    seg_ckpt.load_state_dict(seg_plain.state_dict())
    seg_ckpt.set_gradient_checkpointing(True, every_n_layers=1)
    seg_plain.train()
    seg_ckpt.train()

    seg_plain(ids)["logits"].sum().backward()
    seg_out = seg_ckpt(ids)
    seg_fwd_len = len(seg_ckpt.diagnostics.act_rms)
    assert seg_fwd_len == len(seg_plain.diagnostics.act_rms) > 0
    seg_out["logits"].sum().backward()
    assert len(seg_ckpt.diagnostics.act_rms) == seg_fwd_len
    assert len(seg_ckpt.diagnostics.act_max_over_rms) == seg_fwd_len
