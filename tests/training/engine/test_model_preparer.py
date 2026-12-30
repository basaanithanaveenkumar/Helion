"""Unit tests for ModelPreparer runtime precision and checkpointing setup."""

import copy

import pytest
import torch
import torch.nn as nn
from pydantic import ValidationError

from helion.core.nodes.elr_loop_runner import ElrLoopRunner
from helion.training.engine.model_preparer import ModelPreparer
from helion.training.engine.train_config import TrainConfig


class _TinyCoreBlock(nn.Module):
    """Minimal residual-compatible block for testing nested ElrLoopRunner."""

    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim)

    def forward(self, tokens: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"tokens": torch.tanh(self.proj(tokens))}


class _NestedElrModel(nn.Module):
    """Wrapper holding an ElrLoopRunner as a nested submodule."""

    def __init__(self, truncated_bptt_steps: int | None = None) -> None:
        super().__init__()
        self.core = ElrLoopRunner(
            block=_TinyCoreBlock(dim=8),
            model_dim=8,
            num_loops=3,
            d_cond=4,
            low_rank=2,
            truncated_bptt_steps=truncated_bptt_steps,
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.core(tokens=tokens)["tokens"]


def test_model_preparer_handles_pure_bf16_and_validation() -> None:
    """pure_bf16 casts weights to bf16 and rejects non-bf16 precision."""
    bad = TrainConfig(precision="fp32", pure_bf16=True)
    with pytest.raises(ValueError, match="pure_bf16=True requires precision='bf16'"):
        ModelPreparer.prepare(nn.Linear(4, 4), bad, torch.device("cpu"))

    ok = TrainConfig(precision="bf16", pure_bf16=True)
    moved = ModelPreparer.prepare(nn.Linear(4, 4), ok, torch.device("cpu"))
    assert all(p.dtype == torch.bfloat16 for p in moved.parameters())


def test_model_preparer_calls_set_gradient_checkpointing() -> None:
    """Calls recursive set_gradient_checkpointing when available on model."""
    calls: list[tuple[bool, int]] = []

    class _CkptStub(nn.Module):
        def set_gradient_checkpointing(self, enabled: bool, every_n_layers: int = 1) -> None:
            calls.append((enabled, every_n_layers))

    cfg = TrainConfig(use_gradient_checkpointing=True, checkpoint_every_n_layers=2)
    ModelPreparer.prepare(_CkptStub(), cfg, torch.device("cpu"))
    assert calls == [(True, 2)]


def test_model_preparer_propagates_default_none_tbptt() -> None:
    """Default TrainConfig() propagates truncated_bptt_steps=None onto nested ElrLoopRunner."""
    model = _NestedElrModel(truncated_bptt_steps=2)
    assert model.core.truncated_bptt_steps == 2

    ModelPreparer.prepare(model, TrainConfig(), torch.device("cpu"))
    assert model.core.truncated_bptt_steps is None


def test_model_preparer_propagates_tbptt_and_changes_gradients() -> None:
    """Explicit truncated_bptt_steps=1 propagates to ElrLoopRunner and alters 3-loop gradients."""
    torch.manual_seed(0)
    full_model = _NestedElrModel(truncated_bptt_steps=None)
    # Give adaptive_delta non-zero weights so loop outputs contribute across all 3 loops.
    with torch.no_grad():
        for p in full_model.core.adaptive_delta.parameters():
            p.fill_(0.25)
    trunc_model = copy.deepcopy(full_model)

    ModelPreparer.prepare(full_model, TrainConfig(truncated_bptt_steps=None), torch.device("cpu"))
    ModelPreparer.prepare(trunc_model, TrainConfig(truncated_bptt_steps=1), torch.device("cpu"))
    assert full_model.core.truncated_bptt_steps is None
    assert trunc_model.core.truncated_bptt_steps == 1

    x = torch.randn(2, 4, 8)
    full_model(x).pow(2).mean().backward()
    trunc_model(x).pow(2).mean().backward()

    full_grad = full_model.core.block.proj.weight.grad
    trunc_grad = trunc_model.core.block.proj.weight.grad
    assert full_grad is not None and trunc_grad is not None
    assert not torch.allclose(full_grad, trunc_grad)


def test_train_config_rejects_bool_truncated_bptt_steps() -> None:
    """TrainConfig rejects boolean values for truncated_bptt_steps."""
    with pytest.raises(ValidationError):
        TrainConfig(truncated_bptt_steps=True)  # type: ignore[arg-type]


def test_model_preparer_propagates_route_replay() -> None:
    """route_replay=True and route_replay=False propagate from TrainConfig onto ElrLoopRunner."""
    model = _NestedElrModel()
    assert model.core.route_replay is False

    ModelPreparer.prepare(model, TrainConfig(route_replay=True), torch.device("cpu"))
    assert model.core.route_replay is True

    ModelPreparer.prepare(model, TrainConfig(route_replay=False), torch.device("cpu"))
    assert model.core.route_replay is False


def test_model_preparer_use_compile_plain_and_elr_graph_module() -> None:
    """use_compile=True compiles in-place, preserves state_dict keys, and matches eager."""
    from helion.core.nodes.graph_module import GraphModule
    from helion.core.nodes.sequential_model_expander import SequentialModelExpander

    # 1. Plain nn.Module
    torch.manual_seed(11)
    plain = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 4))
    plain.eval()
    x_plain = torch.randn(2, 8)
    with torch.no_grad():
        eager_plain = plain(x_plain)
    plain_keys_before = list(plain.state_dict().keys())

    compiled_plain = ModelPreparer.prepare(
        plain, TrainConfig(use_compile=True), torch.device("cpu")
    )
    assert list(compiled_plain.state_dict().keys()) == plain_keys_before
    assert not any("_orig_mod." in k for k in compiled_plain.state_dict())
    with torch.no_grad():
        actual_plain = compiled_plain(x_plain)
    torch.testing.assert_close(actual_plain, eager_plain, atol=1e-5, rtol=1e-5)

    # 2. ELR GraphModule (prelude / core.block / coda)
    raw = {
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
                        "max_loops": 2,
                        "d_cond": 8,
                        "low_rank": 4,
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
    torch.manual_seed(22)
    _, spec, blocks = SequentialModelExpander().expand(raw)
    elr = GraphModule(spec, level="model", block_defs=blocks)
    elr.eval()
    tokens = torch.randint(0, 32, (2, 5))
    with torch.no_grad():
        eager_k1 = elr(token_ids=tokens, num_loops=1)["logits"]
        eager_k2 = elr(token_ids=tokens, num_loops=2)["logits"]
    elr_keys_before = list(elr.state_dict().keys())

    compiled_elr = ModelPreparer.prepare(
        elr, TrainConfig(use_compile=True), torch.device("cpu")
    )
    assert list(compiled_elr.state_dict().keys()) == elr_keys_before
    assert not any("_orig_mod." in k for k in compiled_elr.state_dict())
    with torch.no_grad():
        comp_k1 = compiled_elr(token_ids=tokens, num_loops=1)["logits"]
        comp_k2 = compiled_elr(token_ids=tokens, num_loops=2)["logits"]
    torch.testing.assert_close(comp_k1, eager_k1, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(comp_k2, eager_k2, atol=1e-5, rtol=1e-5)


def test_model_preparer_enables_tf32_only_on_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    """ModelPreparer enables TF32 + high matmul precision on CUDA, leaving CPU untouched."""
    precision_calls: list[str] = []
    monkeypatch.setattr(
        torch, "set_float32_matmul_precision", lambda prec: precision_calls.append(prec)
    )
    orig_cuda_tf32 = torch.backends.cuda.matmul.allow_tf32
    orig_cudnn_tf32 = torch.backends.cudnn.allow_tf32

    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

        # CPU: must NOT call set_float32_matmul_precision or flip allow_tf32.
        ModelPreparer.prepare(nn.Linear(4, 4), TrainConfig(precision="fp32"), torch.device("cpu"))
        assert precision_calls == []
        assert torch.backends.cuda.matmul.allow_tf32 is False
        assert torch.backends.cudnn.allow_tf32 is False

        # Mock nn.Module.to so CUDA device move succeeds on CPU-only test runners.
        monkeypatch.setattr(nn.Module, "to", lambda self, *a, **k: self)
        ModelPreparer.prepare(nn.Linear(4, 4), TrainConfig(precision="fp32"), torch.device("cuda"))
        assert precision_calls == ["high"]
        assert torch.backends.cuda.matmul.allow_tf32 is True
        assert torch.backends.cudnn.allow_tf32 is True
    finally:
        torch.backends.cuda.matmul.allow_tf32 = orig_cuda_tf32
        torch.backends.cudnn.allow_tf32 = orig_cudnn_tf32
