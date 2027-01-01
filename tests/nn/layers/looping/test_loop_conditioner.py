"""Unit tests for LoopConditioner."""

import pytest
import torch

from helion.core.registry import LAYERS
from helion.nn.layers.looping.loop_conditioner import LoopConditioner


def test_loop_conditioner_registered() -> None:
    """LoopConditioner is registered in LAYERS under 'loop_conditioner'."""
    assert "loop_conditioner" in LAYERS
    assert LAYERS.get("loop_conditioner") is LoopConditioner


def test_loop_conditioner_nonzero_default_init_and_distinct_outputs() -> None:
    """Default non-zero init yields distinct (1, 1, d_cond) vectors across loop steps/budgets."""
    torch.manual_seed(0)
    cond_mlp = LoopConditioner(d_cond=16, emb_dim=16, max_loops=4)
    out_1_of_2 = cond_mlp(1, 2)
    out_2_of_2 = cond_mlp(2, 2)
    out_2_of_4 = cond_mlp(2, 4, max_loops=4)
    assert out_1_of_2.shape == (1, 1, 16)
    assert not torch.all(out_1_of_2 == 0.0)
    assert not torch.allclose(out_1_of_2, out_2_of_2)
    assert not torch.allclose(out_2_of_2, out_2_of_4)


def test_loop_conditioner_invalid_args_raise() -> None:
    """Invalid constructor or forward arguments raise ValueError."""
    with pytest.raises(ValueError, match="d_cond"):
        LoopConditioner(d_cond=0, emb_dim=16, max_loops=4)
    with pytest.raises(ValueError, match="emb_dim"):
        LoopConditioner(d_cond=16, emb_dim=15, max_loops=4)
    with pytest.raises(ValueError, match="max_loops"):
        LoopConditioner(d_cond=16, emb_dim=16, max_loops=0)

    cond_mlp = LoopConditioner(d_cond=16, emb_dim=16, max_loops=4)
    with pytest.raises(ValueError, match="loop_idx"):
        cond_mlp(0, 2)
    with pytest.raises(ValueError, match="loop_idx"):
        cond_mlp(3, 2)
    with pytest.raises(ValueError, match="loop_idx"):
        cond_mlp(1, 5)


def test_loop_conditioner_caches_in_eval_no_grad_and_invalidates_on_train() -> None:
    cond = LoopConditioner(d_cond=16, emb_dim=8, max_loops=4)
    cond.eval()
    with torch.no_grad():
        c1 = cond(1, 4)
        c2 = cond(1, 4)
        assert c1 is c2
    cond.train()
    c_train = cond(1, 4)
    assert c_train.requires_grad
    assert len(cond._cond_cache) == 0


def test_eval_no_grad_autocast_cache_does_not_leak_bf16_to_fp32() -> None:
    """Spec 2.11: eval+no_grad under CPU bf16 autocast then fp32 returns matching dtypes."""
    torch.manual_seed(37)
    cond = LoopConditioner(d_cond=16, emb_dim=8, max_loops=4)
    cond.eval()

    with torch.no_grad():
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            c_bf16 = cond(1, 4)
            c_bf16_2 = cond(1, 4)
        c_fp32 = cond(1, 4)
        c_fp32_2 = cond(1, 4)

    assert c_bf16.dtype == torch.bfloat16
    assert c_bf16_2 is c_bf16
    assert c_fp32.dtype == torch.float32
    assert c_fp32 is not c_bf16
    assert c_fp32_2 is c_fp32
    assert len(cond._cond_cache) == 2
