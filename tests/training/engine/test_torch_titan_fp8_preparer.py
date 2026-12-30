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


def test_mxfp8_recipe_uses_mx_linear_config_and_quantize_with_filter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """fp8_recipe='mxfp8' calls MXLinearConfig.from_recipe_name('mxfp8_rceil') and quantize_."""
    import sys
    import types

    calls: dict[str, object] = {}
    seen_filter: dict[str, bool] = {}

    class _FakeMXLinearConfig:
        @classmethod
        def from_recipe_name(cls, name: str) -> object:
            calls["recipe_name"] = name
            return ("fake_mx_cfg", name)

    def _fake_quantize_(model: nn.Module, cfg: object, filter_fn=None) -> nn.Module:  # type: ignore[no-untyped-def]
        calls["quantize_cfg"] = cfg
        assert filter_fn is not None
        for fqn, sub in model.named_modules():
            if fqn:
                seen_filter[fqn] = bool(filter_fn(sub, fqn))
        return model

    fake_mx_mod = types.ModuleType("torchao.prototype.mx_formats")
    fake_mx_mod.MXLinearConfig = _FakeMXLinearConfig  # type: ignore[attr-defined]
    fake_quant_mod = types.ModuleType("torchao.quantization")
    fake_quant_mod.quantize_ = _fake_quantize_  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torchao.prototype.mx_formats", fake_mx_mod)
    monkeypatch.setitem(sys.modules, "torchao.quantization", fake_quant_mod)

    model = _TinyLooped()
    cfg = TorchTitanFp8Config(
        enabled=True, fp8_recipe="mxfp8", regional_compile=False, use_fsdp2=False
    )
    TorchTitanFp8Preparer.prepare(model, cfg)

    assert calls["recipe_name"] == "mxfp8_rceil"
    assert calls["quantize_cfg"] == ("fake_mx_cfg", "mxfp8_rceil")
    assert seen_filter["prelude.0"] is True
    assert seen_filter["core.0"] is True
    assert seen_filter["coda.0"] is True
    assert seen_filter["embed"] is False
    assert seen_filter["lm_head"] is False
    assert seen_filter["adaptive_delta"] is False


@pytest.mark.parametrize("failure_mode", ["import_error", "runtime_error", "pre_blackwell"])
def test_mxfp8_falls_back_to_rowwise_float8_with_warning(
    monkeypatch: pytest.MonkeyPatch, failure_mode: str
) -> None:
    """mxfp8 falls back to rowwise Float8Linear + WARNING on import/runtime error or <SM100."""
    import sys
    import types

    import torch
    from loguru import logger

    warnings: list[str] = []
    sink_id = logger.add(
        lambda msg: warnings.append(msg.record["message"])
        if msg.record["level"].name == "WARNING"
        else None,
        level="WARNING",
    )

    fallback_calls: list[dict[str, object]] = []

    class _FakeFloat8Config:
        @classmethod
        def from_recipe_name(cls, name: str) -> object:
            return ("float8_cfg", name)

    def _fake_convert_to_float8_training(
        model: nn.Module, *, config: object = None, module_filter_fn=None  # type: ignore[no-untyped-def]
    ) -> nn.Module:
        fallback_calls.append({"config": config, "filter_fn": module_filter_fn})
        return model

    fake_float8_mod = types.ModuleType("torchao.float8")
    fake_float8_mod.Float8LinearConfig = _FakeFloat8Config  # type: ignore[attr-defined]
    fake_float8_mod.convert_to_float8_training = _fake_convert_to_float8_training  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torchao.float8", fake_float8_mod)

    if failure_mode == "import_error":
        monkeypatch.setitem(sys.modules, "torchao.prototype.mx_formats", None)
    elif failure_mode == "runtime_error":
        fake_mx_mod = types.ModuleType("torchao.prototype.mx_formats")

        class _BoomMXConfig:
            @classmethod
            def from_recipe_name(cls, name: str) -> object:
                raise RuntimeError("unsupported mxfp8")

        fake_mx_mod.MXLinearConfig = _BoomMXConfig  # type: ignore[attr-defined]
        fake_quant_mod = types.ModuleType("torchao.quantization")
        fake_quant_mod.quantize_ = lambda m, c, filter_fn=None: m  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "torchao.prototype.mx_formats", fake_mx_mod)
        monkeypatch.setitem(sys.modules, "torchao.quantization", fake_quant_mod)
    else:
        # Simulate CUDA pre-Blackwell (SM90) device.
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (9, 0))

    try:
        model = _TinyLooped()
        cfg = TorchTitanFp8Config(
            enabled=True, fp8_recipe="mxfp8", regional_compile=False, use_fsdp2=False
        )
        TorchTitanFp8Preparer.prepare(model, cfg)
    finally:
        logger.remove(sink_id)

    assert len(fallback_calls) == 1
    assert fallback_calls[0]["config"] == ("float8_cfg", "rowwise")
    assert len(warnings) >= 1
    assert getattr(model, "_helion_fp8_recipe", None) == "rowwise"


def test_should_convert_module_skips_already_converted_and_diagnostics_uses_effective_recipe(
) -> None:
    """Already-converted MXLinear/Float8Linear are skipped; audit logs effective recipe."""
    import torch

    from helion.training.engine.fp8_diagnostics import Fp8Diagnostics

    class MXLinear(nn.Linear):
        pass

    class Float8Linear(nn.Linear):
        pass

    assert TorchTitanFp8Preparer.should_convert_module("core.0.proj", MXLinear(4, 4), []) is False
    assert (
        TorchTitanFp8Preparer.should_convert_module("core.0.proj", Float8Linear(4, 4), []) is False
    )

    toy = nn.Module()
    toy.proj = Float8Linear(4, 4)
    setattr(toy, "_helion_fp8_recipe", "rowwise")  # noqa: B010
    audit = Fp8Diagnostics(
        toy, TorchTitanFp8Config(enabled=True, fp8_recipe="mxfp8"), torch.device("cpu")
    ).log_startup_audit()
    assert audit["fp8_recipe"] == "rowwise"


def test_rowwise_with_gw_hp_calls_float8_config_and_convert(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """fp8_recipe='rowwise_with_gw_hp' calls Float8LinearConfig.from_recipe_name and convert."""
    import sys
    import types

    calls: dict[str, object] = {}

    class _FakeFloat8Config:
        @classmethod
        def from_recipe_name(cls, name: str) -> object:
            calls["recipe_name"] = name
            return ("float8_cfg", name)

    def _fake_convert_to_float8_training(
        model: nn.Module, *, config: object = None, module_filter_fn=None  # type: ignore[no-untyped-def]
    ) -> nn.Module:
        calls["convert_cfg"] = config
        calls["filter_fn"] = module_filter_fn
        return model

    fake_float8_mod = types.ModuleType("torchao.float8")
    fake_float8_mod.Float8LinearConfig = _FakeFloat8Config  # type: ignore[attr-defined]
    fake_float8_mod.convert_to_float8_training = _fake_convert_to_float8_training  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torchao.float8", fake_float8_mod)

    model = _TinyLooped()
    cfg = TorchTitanFp8Config(
        enabled=True,
        fp8_recipe="rowwise_with_gw_hp",
        regional_compile=False,
        use_fsdp2=False,
    )
    TorchTitanFp8Preparer.prepare(model, cfg)

    assert calls["recipe_name"] == "rowwise_with_gw_hp"
    assert calls["convert_cfg"] == ("float8_cfg", "rowwise_with_gw_hp")
    assert calls["filter_fn"] is not None
    assert getattr(model, "_helion_fp8_recipe", None) == "rowwise_with_gw_hp"


@pytest.mark.parametrize("exc_cls", [ValueError, KeyError, AttributeError])
def test_rowwise_with_gw_hp_falls_back_to_rowwise_with_warning(
    monkeypatch: pytest.MonkeyPatch, exc_cls: type[Exception]
) -> None:
    """Falls back to 'rowwise' with WARNING when from_recipe_name('rowwise_with_gw_hp') fails."""
    import sys
    import types

    from loguru import logger

    warnings: list[str] = []
    sink_id = logger.add(
        lambda msg: warnings.append(msg.record["message"])
        if msg.record["level"].name == "WARNING"
        else None,
        level="WARNING",
    )
    convert_cfgs: list[object] = []

    class _FakeFloat8Config:
        @classmethod
        def from_recipe_name(cls, name: str) -> object:
            if name == "rowwise_with_gw_hp":
                raise exc_cls("unsupported recipe")
            return ("float8_cfg", name)

    def _fake_convert_to_float8_training(
        model: nn.Module, *, config: object = None, module_filter_fn=None  # type: ignore[no-untyped-def]
    ) -> nn.Module:
        convert_cfgs.append(config)
        return model

    fake_float8_mod = types.ModuleType("torchao.float8")
    fake_float8_mod.Float8LinearConfig = _FakeFloat8Config  # type: ignore[attr-defined]
    fake_float8_mod.convert_to_float8_training = _fake_convert_to_float8_training  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torchao.float8", fake_float8_mod)

    try:
        model = _TinyLooped()
        cfg = TorchTitanFp8Config(
            enabled=True,
            fp8_recipe="rowwise_with_gw_hp",
            regional_compile=False,
            use_fsdp2=False,
        )
        TorchTitanFp8Preparer.prepare(model, cfg)
    finally:
        logger.remove(sink_id)

    assert convert_cfgs == [("float8_cfg", "rowwise")]
    assert len(warnings) >= 1
    assert getattr(model, "_helion_fp8_recipe", None) == "rowwise"


def test_rowwise_with_gw_hp_raises_runtime_error_when_torchao_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Still raises RuntimeError when torchao itself cannot be imported."""
    import sys

    monkeypatch.setitem(sys.modules, "torchao", None)
    monkeypatch.setitem(sys.modules, "torchao.float8", None)

    model = _TinyLooped()
    cfg = TorchTitanFp8Config(
        enabled=True,
        fp8_recipe="rowwise_with_gw_hp",
        regional_compile=False,
        use_fsdp2=False,
    )
    with pytest.raises(RuntimeError):
        TorchTitanFp8Preparer.prepare(model, cfg)


def test_should_convert_module_skips_output_gate_and_rtx_pro_6000_patterns() -> None:
    """Default patterns skip output_gate; RTX PRO 6000 patterns skip prelude.g0.0 and coda.g2.1."""
    lin = nn.Linear(8, 8)
    check = TorchTitanFp8Preparer.should_convert_module
    default_patterns = TorchTitanFp8Config(enabled=True).skip_module_patterns

    assert check("core.block.0.attn.output_gate", lin, default_patterns) is False
    assert check("output_gate", lin, default_patterns) is False

    rtx_patterns = [*default_patterns, "prelude.g0", "coda.g2"]
    assert check("core.block.0.attn.output_gate", lin, rtx_patterns) is False
    assert check("prelude.g0.0", lin, rtx_patterns) is False
    assert check("coda.g2.1", lin, rtx_patterns) is False
    assert check("core.block.0.attn.qkv_projection", lin, rtx_patterns) is True
