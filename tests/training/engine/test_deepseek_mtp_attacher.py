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
from helion.training.checkpointing.partial_checkpoint_loader import PartialCheckpointLoader
from helion.training.engine.deepseek_mtp_attacher import DeepSeekMtpAttacher
from helion.training.engine.deepseek_mtp_config import DeepSeekMtpConfig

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
    ("variant", "share_weights", "num_offsets", "ffn_dim", "loop_counts"),
    [
        ("chained", False, 2, 24, [1, 1]),
        ("looped", True, 3, 32, [2, 3, 4]),
    ],
)
def test_attach_chained_and_looped_preserves_trunk_and_outputs(
    variant: str,
    share_weights: bool,
    num_offsets: int,
    ffn_dim: int,
    loop_counts: list[int],
) -> None:
    """Req 2: Attacher inserts deepseek_mtp before lm_head, keeps trunk keys & return_hidden."""
    base_state = _tiny_trunk().state_dict()
    model = _tiny_trunk()
    cfg = DeepSeekMtpConfig(
        variant=variant,  # type: ignore[arg-type]
        num_offsets=num_offsets,
        ffn_hidden_dim=ffn_dim,
    )
    attached = DeepSeekMtpAttacher.attach(model, cfg)

    assert attached is model
    head = model.deepseek_mtp
    assert isinstance(head, DeepSeekMtpHead)
    assert head.share_weights is share_weights
    assert head.num_offsets == num_offsets
    assert head.loop_counts == loop_counts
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


def test_attach_is_idempotent_and_rejects_missing_lm_head() -> None:
    """Req 2: Attaching twice returns same head; missing lm_head at end raises ValueError."""
    model = _tiny_trunk()
    cfg = DeepSeekMtpConfig(variant="chained", num_offsets=2, ffn_hidden_dim=24)
    DeepSeekMtpAttacher.attach(model, cfg)
    first_head = model.deepseek_mtp
    DeepSeekMtpAttacher.attach(model, cfg)
    assert model.deepseek_mtp is first_head

    no_lm_head = _tiny_trunk(include_lm_head_last=False)
    with pytest.raises(ValueError):
        DeepSeekMtpAttacher.attach(no_lm_head, cfg)


@pytest.mark.parametrize("variant", ["chained", "looped"])
def test_attach_on_meta_7b_base_preserves_all_1008_keys(variant: str) -> None:
    """Req 2: Attaching chained/looped MTP to 7B base on meta preserves all 1,008 base keys."""
    raw = yaml.safe_load(_BASE_7B.read_text(encoding="utf-8"))
    _, spec, blocks = SequentialModelExpander().expand(raw)
    with torch.device("meta"):
        base_model = GraphModule(spec, block_defs=blocks, attach_hooks=False)
        mtp_model = GraphModule(spec, block_defs=blocks, attach_hooks=False)
        DeepSeekMtpAttacher.attach(mtp_model, DeepSeekMtpConfig(variant=variant))  # type: ignore[arg-type]

    report = PartialCheckpointLoader.load_matching(mtp_model, base_model.state_dict())
    assert len(report["matched"]) == 1008
    assert report["shape_mismatch"] == []
    assert report["unexpected"] == []
    assert len(report["missing"]) > 0
