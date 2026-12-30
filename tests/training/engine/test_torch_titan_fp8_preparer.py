"""Unit tests for ``TorchTitanFp8Preparer``."""

import pytest
import torch.nn as nn

from helion.training.engine.torch_titan_fp8_config import TorchTitanFp8Config
from helion.training.engine.torch_titan_fp8_preparer import TorchTitanFp8Preparer


class _TinyLooped(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(16, 8)
        self.prelude = nn.ModuleList([nn.Linear(8, 8)])
        self.core = nn.ModuleList([nn.Linear(8, 8)])
        self.coda = nn.ModuleList([nn.Linear(8, 8)])
        self.adaptive_delta = nn.Linear(8, 8)
        self.lm_head = nn.Linear(8, 16)


def test_noop_when_disabled() -> None:
    model = _TinyLooped()
    out = TorchTitanFp8Preparer.prepare(model, TorchTitanFp8Config(enabled=False))
    assert out is model


def test_filter_skips_embeddings_heads_norms_and_loop_conditioning() -> None:
    model = _TinyLooped()
    cfg = TorchTitanFp8Config(enabled=True, regional_compile=False, use_fsdp2=False)
    seen: dict[str, bool] = {}

    def fake_convert(mod: nn.Module, module_filter_fn) -> nn.Module:  # type: ignore[no-untyped-def]
        for fqn, sub in mod.named_modules():
            if fqn:
                seen[fqn] = bool(module_filter_fn(sub, fqn))
        return mod

    TorchTitanFp8Preparer.prepare(model, cfg, convert_fn=fake_convert)
    assert seen["prelude.0"] is True
    assert seen["core.0"] is True
    assert seen["coda.0"] is True
    assert seen["embed"] is False
    assert seen["lm_head"] is False
    assert seen["adaptive_delta"] is False


def test_discovers_core_vs_non_core_blocks_for_compile_and_fsdp2() -> None:
    model = _TinyLooped()
    targets = TorchTitanFp8Preparer._find_block_containers(model)
    assert [(n, is_core) for n, _, is_core in targets] == [
        ("prelude.0", False),
        ("core.0", True),
        ("coda.0", False),
    ]


def test_discovers_core_block_when_core_has_inner_block_attr() -> None:
    class _CoreRunnerStub(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.block = nn.Linear(8, 8)

    class _ElrModelStub(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.prelude = nn.Linear(8, 8)
            self.core = _CoreRunnerStub()
            self.coda = nn.Linear(8, 8)

    model = _ElrModelStub()
    targets = TorchTitanFp8Preparer._find_block_containers(model)
    assert [(n, is_core) for n, _, is_core in targets] == [
        ("prelude", False),
        ("core.block", True),
        ("coda", False),
    ]
    assert targets[1][1] is model.core.block


def test_skip_module_patterns_skips_cond_and_allows_fused_projections() -> None:
    cfg = TorchTitanFp8Config(enabled=True)
    patterns = cfg.skip_module_patterns
    lin = nn.Linear(8, 8)
    check = TorchTitanFp8Preparer.should_convert_module
    assert check("core.block.0.attn_cond", lin, patterns) is False
    assert check("core.block.0.ffn_cond", lin, patterns) is False
    assert check("core.block.0.attn.qkv_projection", lin, patterns) is True
    assert (
        TorchTitanFp8Preparer.should_convert_module("core.block.0.ffn.gate_up", lin, patterns)
        is True
    )


def test_model_preparer_defers_compile_when_torch_titan_fp8_regional_compile_enabled(
    monkeypatch,  # type: ignore[no-untyped-def]
) -> None:
    import torch

    from helion.training.engine.model_preparer import ModelPreparer
    from helion.training.engine.train_config import TrainConfig

    called = False

    def _fake_apply_compile(_moved: nn.Module) -> None:
        nonlocal called
        called = True

    monkeypatch.setattr(ModelPreparer, "_apply_compile", staticmethod(_fake_apply_compile))
    cfg = TrainConfig(
        precision="fp32",
        use_compile=True,
        torch_titan_fp8=TorchTitanFp8Config(enabled=True, regional_compile=True),
    )
    ModelPreparer.prepare(_TinyLooped(), cfg, torch.device("cpu"))
    assert called is False


def test_regional_compile_uses_leaves_and_falls_back_to_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regional compile prefers attention/SwiGLU leaves; block compile only when none exist."""
    from helion.training.engine import torch_titan_fp8_preparer as prep_mod

    cfg = TorchTitanFp8Config(enabled=True, regional_compile=True)
    monkeypatch.setattr(prep_mod.CompileTargets, "compile_leaves", staticmethod(lambda _m: 5))
    assert TorchTitanFp8Preparer._apply_regional_compile(_TinyLooped(), cfg) == 5

    compiled: list[str] = []
    monkeypatch.setattr(prep_mod.CompileTargets, "compile_leaves", staticmethod(lambda _m: 0))
    monkeypatch.setattr(nn.Module, "compile", lambda self, *a, **k: compiled.append("x"))
    assert TorchTitanFp8Preparer._apply_regional_compile(_TinyLooped(), cfg) == 3
    assert len(compiled) == 3
