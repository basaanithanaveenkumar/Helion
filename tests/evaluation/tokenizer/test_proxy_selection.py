"""Unit tests for Helion's Stage 2 and Stage 3 ProxySelection decision rules."""

import pytest

from helion.evaluation.tokenizer.proxy_selection import ProxySelection


def test_stage2_selects_clear_lowest_bpb_winner_and_preserves_metadata() -> None:
    """Spec §5 (ProxySelection): selects lowest BPB when gap exceeds near_tie_bpb_margin."""
    selector = ProxySelection(
        target_embedding_share=0.12,
        max_embedding_share_gap=0.15,
        near_tie_bpb_margin=0.005,
    )
    candidates = [
        {"vocab_size": 65536, "bpb": 0.890, "embedding_share": 0.18, "run_id": "r64"},
        {"vocab_size": 32768, "bpb": 0.870, "embedding_share": 0.14, "run_id": "r32"},
        {"vocab_size": 131072, "bpb": 0.915, "embedding_share": 0.24, "run_id": "r128"},
    ]
    decision = selector.select_stage2_finalists(candidates)

    assert set(decision.keys()) == {
        "winner",
        "ranked",
        "near_tie_promoted",
        "embedding_share_warnings",
    }
    assert decision["winner"]["vocab_size"] == 32768
    assert decision["winner"]["run_id"] == "r32"
    assert decision["near_tie_promoted"] is False
    assert decision["embedding_share_warnings"] == []
    assert [c["vocab_size"] for c in decision["ranked"]] == [32768, 65536, 131072]


def test_stage2_promotes_larger_vocab_on_near_tie() -> None:
    """Spec §5 (ProxySelection): promotes larger vocab when BPB is within near_tie_bpb_margin."""
    selector = ProxySelection(near_tie_bpb_margin=0.005)
    candidates = [
        {"vocab_size": 32768, "bpb": 0.850, "embedding_share": 0.13},
        {"vocab_size": 65536, "bpb": 0.854, "embedding_share": 0.19},  # +0.004 <= 0.005
        {"vocab_size": 131072, "bpb": 0.870, "embedding_share": 0.25},
    ]
    decision = selector.select_stage2_finalists(candidates)

    assert decision["winner"]["vocab_size"] == 65536
    assert decision["near_tie_promoted"] is True


def test_stage2_emits_warning_when_embedding_share_gap_exceeds_threshold() -> None:
    """Spec §5 (ProxySelection): warns if proxy embedding_share deviates past max gap."""
    selector = ProxySelection(target_embedding_share=0.12, max_embedding_share_gap=0.15)
    candidates = [
        {"vocab_size": 32768, "bpb": 0.860, "embedding_share": 0.16},
        # |0.40 - 0.12| = 0.28 > max_embedding_share_gap (0.15).
        {"vocab_size": 131072, "bpb": 0.858, "embedding_share": 0.40},
    ]
    decision = selector.select_stage2_finalists(candidates)
    assert len(decision["embedding_share_warnings"]) >= 1
    assert any("131072" in msg for msg in decision["embedding_share_warnings"])


def test_stage3_seed_noise_prefers_smaller_unless_scaling_or_multilingual() -> None:
    """Spec §5 (ProxySelection): within seed noise prefers smaller unless scaling/multilingual."""
    finalists = [
        {"vocab_size": 32768, "bpb": 0.7820},
        {"vocab_size": 65536, "bpb": 0.7805},  # gap 0.0015 <= 0.003
    ]

    default_sel = ProxySelection(
        seed_noise_bpb_threshold=0.003,
        expect_scale_or_multilingual=False,
    )
    res_default = default_sel.select_stage3_winner(finalists)
    assert set(res_default.keys()) == {"winner", "reason", "within_seed_noise"}
    assert res_default["within_seed_noise"] is True
    assert res_default["winner"]["vocab_size"] == 32768
    assert isinstance(res_default["reason"], str) and len(res_default["reason"]) > 0

    scale_sel = ProxySelection(
        seed_noise_bpb_threshold=0.003,
        expect_scale_or_multilingual=True,
    )
    res_scale = scale_sel.select_stage3_winner(finalists)
    assert res_scale["within_seed_noise"] is True
    assert res_scale["winner"]["vocab_size"] == 65536


def test_stage3_clear_bpb_gap_picks_lowest_bpb_winner() -> None:
    """Spec §5 (ProxySelection): outside seed noise, Stage 3 picks strictly lowest BPB."""
    selector = ProxySelection(
        seed_noise_bpb_threshold=0.003,
        expect_scale_or_multilingual=False,
    )
    finalists = [
        {"vocab_size": 32768, "bpb": 0.795},
        {"vocab_size": 65536, "bpb": 0.775},
    ]
    res = selector.select_stage3_winner(finalists)
    assert res["within_seed_noise"] is False
    assert res["winner"]["vocab_size"] == 65536


def test_empty_candidates_or_finalists_raises_value_error() -> None:
    """Spec §5 (ProxySelection): empty candidate or finalist lists raise ValueError."""
    selector = ProxySelection()
    with pytest.raises(ValueError):
        selector.select_stage2_finalists([])
    with pytest.raises(ValueError):
        selector.select_stage3_winner([])
