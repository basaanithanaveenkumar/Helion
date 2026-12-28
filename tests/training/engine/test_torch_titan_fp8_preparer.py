"""Unit tests for ``TorchTitanFp8Preparer``."""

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
