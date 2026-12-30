"""Unit and integration tests for ElrKvCache (per_loop and last_loop modes)."""

import pytest
import torch

from helion.core.kv_cache_context import get_active_kv_cache
from helion.core.nodes.graph_module import GraphModule
from helion.core.nodes.sequential_model_expander import SequentialModelExpander
from helion.inference.elr_kv_cache import ElrKvCache


def _tiny_hybrid_elr_yaml(window_size: int = 4) -> dict[str, object]:
    """Return a tiny ELR GraphModule spec containing both GQA and SWA layers with RoPE."""
    return {
        "defaults": {
            "model_dim": 16,
            "vocab_size": 32,
            "max_seq_len": 32,
            "num_layers": 4,
            "effective_depth": 6,
            "positional_encoding": {"type": "rope", "theta": 10000.0},
        },
        "blocks": {
            "gqa_layer": {
                "type": "transformer_layer",
                "operation_order": ["norm", "self_attn", "norm", "ffn"],
                "ops": {
                    "norm": {"type": "rms_norm", "eps": 1e-6},
                    "self_attn": {
                        "type": "grouped_query_attention",
                        "num_heads": 4,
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
            "swa_layer": {
                "type": "transformer_layer",
                "operation_order": ["norm", "self_attn", "norm", "ffn"],
                "ops": {
                    "norm": {"type": "rms_norm", "eps": 1e-6},
                    "self_attn": {
                        "type": "sliding_window_attention",
                        "num_heads": 4,
                        "num_kv_heads": 2,
                        "window_size": window_size,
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
            "hybrid_core": {
                "inputs": {"tokens": {"shape": ["B", "T", "D"], "dtype": "floating"}},
                "sequence": [
                    {"name": "swa", "type": "swa_layer"},
                    {"name": "gqa", "type": "gqa_layer"},
                ],
                "outputs": {
                    "tokens": {
                        "from": "gqa.tokens",
                        "shape": ["B", "T", "D"],
                        "dtype": "floating",
                    },
                },
            },
        },
        "models": {
            "tiny_hybrid_elr": {
                "inputs": {"token_ids": {"shape": ["B", "T"], "dtype": "int64"}},
                "sequence": [
                    {"name": "embed", "type": "token_embedding_block"},
                    {"name": "prelude", "type": "gqa_layer", "stack": 1},
                    {
                        "name": "core",
                        "type": "hybrid_core",
                        "loop": 2,
                        "loop_mode": "elr",
                        "max_loops": 4,
                        "d_cond": 8,
                        "low_rank": 4,
                    },
                    {"name": "coda", "type": "swa_layer", "stack": 1},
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


def _build_tiny_hybrid_model(seed: int = 42, window_size: int = 4) -> GraphModule:
    """Build a deterministic tiny hybrid ELR model with non-trivial multi-loop updates."""
    torch.manual_seed(seed)
    _, spec, blocks = SequentialModelExpander().expand(_tiny_hybrid_elr_yaml(window_size))
    model = GraphModule(spec, level="model", block_defs=blocks)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "adaptive_delta" in name or "entry_modulation" in name:
                param.normal_(mean=0.0, std=0.1)
    model.eval()
    return model


def _decode_autoregressive(
    model: GraphModule,
    token_ids: torch.Tensor,
    prefill_len: int,
    num_loops: int,
    cache: ElrKvCache,
) -> torch.Tensor:
    """Run prefill + step-by-step autoregressive decode and return concatenated logits."""
    chunks: list[torch.Tensor] = []
    with torch.no_grad():
        with cache.step(prefill_len):
            prefill_logits = model(token_ids=token_ids[:, :prefill_len], num_loops=num_loops)[
                "logits"
            ]
        chunks.append(prefill_logits)
        for pos in range(prefill_len, token_ids.shape[1]):
            with cache.step(1):
                step_logits = model(
                    token_ids=token_ids[:, pos : pos + 1], num_loops=num_loops
                )["logits"]
            chunks.append(step_logits)
    return torch.cat(chunks, dim=1)


@pytest.mark.parametrize("num_loops", [1, 4])
def test_per_loop_cache_matches_uncached_forward_gqa_swa_rope(num_loops: int) -> None:
    """per_loop prefill + decode matches uncached multi-loop forward within atol=1e-5."""
    model = _build_tiny_hybrid_model(seed=101, window_size=4)
    torch.manual_seed(202)
    token_ids = torch.randint(0, 32, (2, 9))

    with torch.no_grad():
        expected = model(token_ids=token_ids, num_loops=num_loops)["logits"]

    cache = ElrKvCache(mode="per_loop")
    actual = _decode_autoregressive(
        model, token_ids, prefill_len=3, num_loops=num_loops, cache=cache
    )
    assert cache.seq_len == token_ids.shape[1]
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_last_loop_cache_matches_k1_and_uses_exact_1x_memory_at_k4() -> None:
    """last_loop matches uncached at k=1, runs cleanly at k=4, and keeps 1x KV memory."""
    model = _build_tiny_hybrid_model(seed=303, window_size=4)
    torch.manual_seed(404)
    token_ids = torch.randint(0, 32, (2, 8))

    with torch.no_grad():
        expected_k1 = model(token_ids=token_ids, num_loops=1)["logits"]

    cache_k1 = ElrKvCache(mode="last_loop")
    actual_k1 = _decode_autoregressive(
        model, token_ids, prefill_len=3, num_loops=1, cache=cache_k1
    )
    torch.testing.assert_close(actual_k1, expected_k1, atol=1e-5, rtol=1e-5)

    cache_k4 = ElrKvCache(mode="last_loop")
    actual_k4 = _decode_autoregressive(
        model, token_ids, prefill_len=3, num_loops=4, cache=cache_k4
    )
    assert actual_k4.shape == expected_k1.shape
    assert torch.isfinite(actual_k4).all()
    assert cache_k4.memory_bytes() == cache_k1.memory_bytes()
    assert cache_k4.num_slots() == cache_k1.num_slots()

    cache_per_k4 = ElrKvCache(mode="per_loop")
    _decode_autoregressive(model, token_ids, prefill_len=3, num_loops=4, cache=cache_per_k4)
    assert cache_k4.memory_bytes() < cache_per_k4.memory_bytes()
    assert cache_k4.num_slots() < cache_per_k4.num_slots()


def test_last_loop_overwrites_uncommitted_slot_and_reads_final_loop_past() -> None:
    """In last_loop mode, loop i overwrites [committed:] and reads earlier final-loop K/V."""
    cache = ElrKvCache(mode="last_loop")
    layer_id = 7

    # Token 0: loop 1 writes 1.0, loop 2 overwrites with 2.0 (final loop).
    k0_l1 = torch.full((1, 2, 1, 4), 1.0)
    v0_l1 = torch.full((1, 2, 1, 4), 10.0)
    k0_l2 = torch.full((1, 2, 1, 4), 2.0)
    v0_l2 = torch.full((1, 2, 1, 4), 20.0)
    with cache.step(1):
        cache.set_loop_idx(1)
        out_k, out_v = cache.update(layer_id, k0_l1, v0_l1)
        assert out_k.shape == (1, 2, 1, 4)
        torch.testing.assert_close(out_k, k0_l1)
        cache.set_loop_idx(2)
        out_k, out_v = cache.update(layer_id, k0_l2, v0_l2)
        assert out_k.shape == (1, 2, 1, 4)
        torch.testing.assert_close(out_k, k0_l2)
        torch.testing.assert_close(out_v, v0_l2)

    # Token 1: loop 1 sees token 0's final-loop (2.0) + token 1 loop 1 (3.0).
    # Loop 2 overwrites only [committed:] so it sees [2.0, 4.0].
    k1_l1 = torch.full((1, 2, 1, 4), 3.0)
    v1_l1 = torch.full((1, 2, 1, 4), 30.0)
    k1_l2 = torch.full((1, 2, 1, 4), 4.0)
    v1_l2 = torch.full((1, 2, 1, 4), 40.0)
    with cache.step(1):
        cache.set_loop_idx(1)
        out_k, out_v = cache.update(layer_id, k1_l1, v1_l1)
        assert out_k.shape == (1, 2, 2, 4)
        torch.testing.assert_close(out_k[:, :, :1, :], k0_l2)
        torch.testing.assert_close(out_k[:, :, 1:, :], k1_l1)

        cache.set_loop_idx(2)
        out_k, out_v = cache.update(layer_id, k1_l2, v1_l2)
        assert out_k.shape == (1, 2, 2, 4)
        torch.testing.assert_close(out_k[:, :, :1, :], k0_l2)
        torch.testing.assert_close(out_k[:, :, 1:, :], k1_l2)
        torch.testing.assert_close(out_v[:, :, :1, :], v0_l2)
        torch.testing.assert_close(out_v[:, :, 1:, :], v1_l2)


def test_swa_window_trimming_caps_cached_length_on_advance() -> None:
    """advance() trims SWA cache slots to window_size."""
    cache = ElrKvCache(mode="last_loop")
    layer_id = 11
    window_size = 3

    for step_idx in range(6):
        k = torch.full((1, 2, 1, 4), float(step_idx))
        v = torch.full((1, 2, 1, 4), float(step_idx))
        with cache.step(1):
            full_k, _ = cache.update(layer_id, k, v, window_size=window_size)
            assert full_k.shape[2] <= window_size

    stored_k, stored_v = cache._store[(layer_id, 0)]
    assert stored_k.shape[2] == window_size
    assert stored_v.shape[2] == window_size
    expected_vals = torch.tensor([3.0, 4.0, 5.0]).view(1, 1, 3, 1).expand_as(stored_k)
    torch.testing.assert_close(stored_k, expected_vals)


def test_invalid_arguments_raise_value_error() -> None:
    """Invalid mode, negative loop_idx, and negative num_tokens raise ValueError."""
    with pytest.raises(ValueError, match="mode"):
        ElrKvCache(mode="invalid")  # type: ignore[arg-type]

    cache = ElrKvCache()
    with pytest.raises(ValueError, match="loop_idx"):
        cache.set_loop_idx(-1)
    with pytest.raises(ValueError, match="num_tokens"):
        cache.advance(-1)


def test_step_resets_context_var_on_exception() -> None:
    """step() resets active KV cache ContextVar and skips advance() if an exception occurs."""
    cache = ElrKvCache(mode="last_loop")
    assert get_active_kv_cache() is None

    with pytest.raises(RuntimeError, match="boom"):
        with cache.step(2):
            assert get_active_kv_cache() is cache
            raise RuntimeError("boom")

    assert get_active_kv_cache() is None
    assert cache.seq_len == 0
