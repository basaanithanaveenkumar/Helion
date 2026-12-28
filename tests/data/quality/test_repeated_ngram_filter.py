"""Unit tests for ``RepeatedNgramFilter``."""

import pytest

from helion.data.quality.repeated_ngram_filter import RepeatedNgramFilter


def test_accepts_normal_text_and_rejects_degenerate_repeats() -> None:
    flt = RepeatedNgramFilter(max_repeats=8, min_n=1, max_n=4)
    assert flt("A varied sentence with distinct vocabulary words across the paragraph.")
    degenerate = " ".join(["<td></td>"] * 12)
    assert not flt(degenerate)


def test_validates_bounds() -> None:
    with pytest.raises(ValueError, match="max_repeats"):
        RepeatedNgramFilter(max_repeats=1)
    with pytest.raises(ValueError, match="min_n"):
        RepeatedNgramFilter(min_n=4, max_n=2)
