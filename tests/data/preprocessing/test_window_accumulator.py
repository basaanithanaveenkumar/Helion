"""Unit tests for WindowAccumulator packed-token window buffering."""

from helion.data.preprocessing.window_accumulator import WindowAccumulator


def test_window_accumulator_flushes_windows_and_tracks_domain_and_bytes() -> None:
    """Documents with eos_id flush full (seq_len + 1) windows with majority domain and bytes."""
    eos_id = 99
    acc = WindowAccumulator(seq_len=4)

    doc_a = [10, 11, 12, eos_id]
    assert list(acc.add(doc_a, domain_id=1, bytes_per_tok=3.0)) == []

    doc_b = [20, 21, 22, eos_id]
    flushed = list(acc.add(doc_b, domain_id=2, bytes_per_tok=2.0))
    assert len(flushed) == 1
    win_toks, (win_dom, win_bytes) = flushed[0]
    assert win_toks == [10, 11, 12, eos_id, 20]
    assert len(win_toks) == acc.seq_len + 1
    assert win_dom == 1
    assert win_bytes == 12


def test_window_accumulator_pads_remainder_and_skips_singleton() -> None:
    """flush_padded right-pads trailing >=2-token remainder and ignores <2-token tail."""
    eos_id, pad_id = 99, 0
    acc = WindowAccumulator(seq_len=4)
    list(acc.add([7, 8, eos_id], domain_id=3, bytes_per_tok=2.5))

    padded = acc.flush_padded(pad_id=pad_id)
    assert padded is not None
    toks, (dom, byte_count) = padded
    assert toks == [7, 8, eos_id, pad_id, pad_id]
    assert dom == 3
    assert byte_count == round(3 * 2.5)
    assert acc.flush_padded(pad_id=pad_id) is None

    singleton = WindowAccumulator(seq_len=4)
    list(singleton.add([eos_id], domain_id=0, bytes_per_tok=1.0))
    assert singleton.flush_padded(pad_id=pad_id) is None
