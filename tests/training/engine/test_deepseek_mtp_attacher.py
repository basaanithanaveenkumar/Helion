"""Unit and meta-device tests for DeepSeekMtpAttacher (Section 10 blind spec verification)."""

from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from helion.core.nodes.graph_module import GraphModule
from helion.core.nodes.graph_validator import GraphValidator
from helion.core.nodes.sequential_model_expander import SequentialModelExpander
from helion.nn.blocks.heads.deepseek_mtp_head import DeepSeekMtpHead
from helion.nn.layers.looping.adaptive_delta_update import AdaptiveDeltaUpdate
from helion.nn.layers.looping.entry_modulation import EntryModulation
from helion.nn.layers.looping.loop_conditioned_sublayer import LoopConditionedSublayer
from helion.training.checkpointing.partial_checkpoint_loader import PartialCheckpointLoader
from helion.training.engine.compile_targets import CompileTargets
from helion.training.engine.deepseek_mtp_attacher import DeepSeekMtpAttacher
from helion.training.engine.deepseek_mtp_config import DeepSeekMtpConfig
from helion.training.engine.torch_titan_fp8_config import TorchTitanFp8Config
from helion.training.engine.torch_titan_fp8_preparer import TorchTitanFp8Preparer
from helion.training.optimizers.muon_8bit_builder import Muon8BitBuilder

_REPO = Path(__file__).resolve().parents[3]
_BASE_7B = _REPO / "configs/models/helion_7b/dense_looped_k1_8.yaml"


def _tiny_trunk(include_lm_head_last: bool = True) -> GraphModule:
    """Build a tiny non-MTP GraphModule trunk ending in final_norm or lm_head."""
    raw: dict[str, Any] = {
        "defaults": {
            "model_dim": 16,
            "vocab_size": 32,
            "max_seq_len": 32,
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
                        "qk_norm": {"type": "rms_norm", "eps": 1e-6},
                        "flash_attention": "off",
                        "bias": False,
                        "dropout": 0.0,
                    },
                    "ffn": {"type": "swiglu_ffn", "hidden_dim": 32, "bias": False, "dropout": 0.0},
                },
            }
        },
        "models": {
            "tiny": {
                "inputs": {"input_ids": {"shape": ["B", "T"], "dtype": "int64"}},
                "sequence": [
                    {"name": "embed", "type": "token_embedding_block"},
                    {"name": "prelude", "type": "layer", "stack": 1},
                    {"name": "core", "type": "layer", "stack": 1},
                    {"name": "coda", "type": "layer", "stack": 1},
                    {"name": "final_norm", "type": "output_norm", "eps": 1e-6},
                    *(
                        [{"name": "lm_head", "type": "causal_lm_head", "tie_embeddings": False}]
                        if include_lm_head_last
                        else []
                    ),
                ],
                "outputs": {
                    "logits": {
                        "from": "lm_head.logits" if include_lm_head_last else "final_norm.tokens",
                        "shape": ["B", "T", 32 if include_lm_head_last else 16],
                        "dtype": "floating",
                    }
                },
            }
        },
    }
    _, spec, blocks = SequentialModelExpander().expand(raw)
    GraphValidator(blocks).validate(spec, level="model", node_path="model")
    return GraphModule(spec, level="model", block_defs=blocks, attach_hooks=False)


@pytest.mark.parametrize(
    ("variant", "share_weights", "use_elr", "num_layers", "num_offsets", "loop_counts"),
    [
        ("chained", False, False, 1, 2, [1, 1]),
        ("looped", True, False, 2, 3, [2, 3, 4]),
        ("elr_looped", True, True, 2, 3, [2, 3, 4]),
        ("elr_chained", False, True, 1, 2, [1, 1]),
    ],
)
def test_attach_all_four_variants_preserves_trunk_and_outputs(
    variant: str,
    share_weights: bool,
    use_elr: bool,
    num_layers: int,
    num_offsets: int,
    loop_counts: list[int],
) -> None:
    """Attacher supports all 4 variants, preserves trunk keys, and wires ELR attributes."""
    base_state = _tiny_trunk().state_dict()
    model = _tiny_trunk()
    cfg = DeepSeekMtpConfig(
        variant=variant,  # type: ignore[arg-type]
        num_offsets=num_offsets,
        ffn_hidden_dim=32,
        d_cond=16,
        low_rank=8,
    )
    attached = DeepSeekMtpAttacher.attach(model, cfg)

    assert attached is model
    head = model.deepseek_mtp
    assert isinstance(head, DeepSeekMtpHead)
    assert head.share_weights is share_weights
    assert head.use_elr is use_elr
    assert head.num_layers_per_stage == num_layers
    assert head.num_offsets == num_offsets
    assert head.loop_counts == loop_counts
    assert (head.loop_conditioner is not None) is use_elr
    assert (head.adaptive_delta is not None) is use_elr
    assert (head.entry_modulation is not None) is (use_elr and share_weights)
    assert model.exec_order[-2:] == ["deepseek_mtp", "lm_head"]
    assert "mtp_hidden_states" in model.outputs_cfg
    assert any(p.name == "mtp_hidden_states" for p in model.output_ports)

    report = PartialCheckpointLoader.load_matching(model, base_state)
    assert len(report["matched"]) == len(base_state)
    assert report["shape_mismatch"] == []
    assert report["unexpected"] == []

    out = model(torch.randint(0, 32, (2, 6)), return_hidden=True)
    assert "hidden_states" in out and "mtp_hidden_states" in out
    assert sorted(out["mtp_hidden_states"].keys()) == list(range(2, num_offsets + 2))


def test_fp8_muon_and_compile_routing_on_elr_looped_head() -> None:
    """FP8 skips ELR modules, Muon skips ELR params while keeping attn/ffn, compile finds leaves."""
    model = _tiny_trunk()
    cfg = DeepSeekMtpConfig(
        variant="elr_looped",
        num_offsets=2,
        ffn_hidden_dim=32,
        d_cond=16,
        low_rank=8,
    )
    DeepSeekMtpAttacher.attach(model, cfg)

    skip_patterns = TorchTitanFp8Config().skip_module_patterns
    elr_tokens = ("attn_cond", "ffn_cond", "loop_conditioner", "entry_modulation", "adaptive_delta")
    for token in elr_tokens:
        assert token in skip_patterns

    fp8_names = [
        name
        for name, mod in model.named_modules()
        if name.startswith("deepseek_mtp.")
        and TorchTitanFp8Preparer.should_convert_module(name, mod, skip_patterns)
    ]
    assert fp8_names
    assert not any(tok in name for name in fp8_names for tok in elr_tokens)

    muon = Muon8BitBuilder()
    for name, param in model.named_parameters():
        if not name.startswith("deepseek_mtp."):
            continue
        is_muon = muon._is_muon_param(name, param)
        if any(tok in name for tok in elr_tokens):
            assert not is_muon, name
        elif param.ndim >= 2 and any(k in name for k in ("self_attn", "ffn")):
            assert is_muon, name

    leaf_types = {
        type(mod)
        for fqn, mod in CompileTargets.find_leaves(model)
        if fqn.startswith("deepseek_mtp.")
    }
    assert LoopConditionedSublayer in leaf_types
    assert EntryModulation in leaf_types
    assert AdaptiveDeltaUpdate in leaf_types


def test_attach_is_idempotent_and_rejects_missing_lm_head() -> None:
    """Attaching twice returns same head; missing lm_head at end raises ValueError."""
    model = _tiny_trunk()
    cfg = DeepSeekMtpConfig(variant="chained", num_offsets=2, ffn_hidden_dim=24)
    DeepSeekMtpAttacher.attach(model, cfg)
    first_head = model.deepseek_mtp
    DeepSeekMtpAttacher.attach(model, cfg)
    assert model.deepseek_mtp is first_head

    no_lm_head = _tiny_trunk(include_lm_head_last=False)
    with pytest.raises(ValueError):
        DeepSeekMtpAttacher.attach(no_lm_head, cfg)


@pytest.mark.parametrize("variant", ["chained", "looped", "elr_looped", "elr_chained"])
def test_attach_on_meta_7b_base_preserves_all_1008_keys(variant: str) -> None:
    """Attaching all 4 MTP variants to 7B base on meta preserves all 1,008 base keys."""
    raw = yaml.safe_load(_BASE_7B.read_text(encoding="utf-8"))
    _, spec, blocks = SequentialModelExpander().expand(raw)
    with torch.device("meta"):
        base_model = GraphModule(spec, block_defs=blocks, attach_hooks=False)
        mtp_model = GraphModule(spec, block_defs=blocks, attach_hooks=False)
        DeepSeekMtpAttacher.attach(mtp_model, DeepSeekMtpConfig(variant=variant))  # type: ignore[arg-type]

    assert "mtp_hidden_states" not in base_model.outputs_cfg
    head = mtp_model.deepseek_mtp
    assert isinstance(head, DeepSeekMtpHead)
    assert head.shared_stage.ffn_hidden_dim == 8192 if head.shared_stage is not None else (
        head.stages is not None and head.stages[0].ffn_hidden_dim == 8192  # type: ignore[union-attr]
    )

    report = PartialCheckpointLoader.load_matching(mtp_model, base_model.state_dict())
    assert len(report["matched"]) == 1008
    assert report["shape_mismatch"] == []
    assert report["unexpected"] == []
    assert len(report["missing"]) > 0


def test_attach_elr_looped_moe_forwards_fields_and_preserves_trunk() -> None:
    """Spec 2.6: DeepSeekMtpAttacher attaches elr_looped_moe, forwards all 7 fields, keeps trunk."""
    from helion.nn.layers.looping.offset_conditioner import OffsetConditioner

    base_state = _tiny_trunk().state_dict()
    model = _tiny_trunk()
    cfg = DeepSeekMtpConfig(
        variant="elr_looped_moe",
        num_offsets=3,
        ffn_hidden_dim=32,
        d_cond=16,
        low_rank=8,
        offset_dim=16,
        offset_emb_dim=16,
        num_routed_experts=4,
        num_shared_experts=1,
        top_k=2,
        expert_hidden_dim=16,
    )
    DeepSeekMtpAttacher.attach(model, cfg)
    head = model.deepseek_mtp
    assert isinstance(head, DeepSeekMtpHead)
    assert head.share_weights is True
    assert head.use_elr is True
    assert head.use_moe is True
    assert head.offset_dim == 16
    assert isinstance(head.offset_embed, OffsetConditioner)
    assert head.offset_embed.emb_dim == 16
    assert head.shared_stage is not None
    assert head.shared_stage.use_moe is True
    assert head.shared_stage.offset_dim == 16

    report = PartialCheckpointLoader.load_matching(model, base_state)
    assert len(report["matched"]) == len(base_state)
    assert report["shape_mismatch"] == []
    assert report["unexpected"] == []

    out = model(torch.randint(0, 32, (2, 6)), return_hidden=True)
    assert "mtp_hidden_states" in out
    assert "mtp_aux_loss" in out
    assert out["mtp_aux_loss"].ndim == 0
    assert len(model.diagnostics.expert_load) == 2
