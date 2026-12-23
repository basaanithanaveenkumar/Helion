"""Unit tests for Helion's SHA-256 and 13-gram MinHash-lite DuplicateDetector."""

import pytest

from helion.data.quality.duplicate_detector import DuplicateDetector


def _make_long_doc(prefix: str, tail_token: str = "end_00", num_words: int = 50) -> str:
    """Build a multi-word document so both word and char 13-grams have rich support."""
    body = " ".join(f"{prefix}_word_{idx:02d}" for idx in range(num_words - 1))
    return f"{body} {tail_token}"


def test_empty_summary_before_checks() -> None:
    """Spec §5 (DuplicateDetector): initial summary reports zero counts and 0.0 rate."""
    detector = DuplicateDetector(ngram_size=13, num_hashes=32, jaccard_threshold=0.8, seed=42)
    stats = detector.summary()
    assert set(stats.keys()) == {
        "total",
        "exact_duplicates",
        "near_duplicates",
        "duplicate_rate",
    }
    assert stats["total"] == 0
    assert stats["exact_duplicates"] == 0
    assert stats["near_duplicates"] == 0
    assert stats["duplicate_rate"] == 0.0


def test_exact_and_near_duplicate_detection_and_summary_rates() -> None:
    """Spec §5 (DuplicateDetector): flags exact SHA-256 and 13-gram near-duplicates."""
    detector = DuplicateDetector(ngram_size=13, num_hashes=64, jaccard_threshold=0.8, seed=42)

    doc_alpha = _make_long_doc("alpha", tail_token="v1")
    doc_alpha_near = _make_long_doc("alpha", tail_token="v2")
    doc_beta = _make_long_doc("completely_distinct_beta", tail_token="v1")

    first = detector.check(doc_alpha)
    assert first == {
        "is_exact_duplicate": False,
        "is_near_duplicate": False,
        "is_duplicate": False,
    }

    exact = detector.check(doc_alpha)
    assert exact["is_exact_duplicate"] is True
    assert exact["is_duplicate"] is True

    near = detector.check(doc_alpha_near)
    assert near["is_exact_duplicate"] is False
    assert near["is_near_duplicate"] is True
    assert near["is_duplicate"] is True

    distinct = detector.check(doc_beta)
    assert distinct == {
        "is_exact_duplicate": False,
        "is_near_duplicate": False,
        "is_duplicate": False,
    }

    stats = detector.summary()
    assert stats["total"] == 4
    assert stats["exact_duplicates"] == 1
    assert stats["near_duplicates"] == 1
    # 2 duplicates out of 4 checked documents = 0.5 exact float rate.
    assert abs(stats["duplicate_rate"] - 0.5) <= 1e-6


def test_short_documents_below_ngram_size_handled_safely() -> None:
    """Spec §5 (DuplicateDetector): short texts work for exact SHA-256 without crashing."""
    detector = DuplicateDetector(ngram_size=13, num_hashes=16, jaccard_threshold=0.8, seed=7)
    res_1 = detector.check("short A")
    res_2 = detector.check("short B")
    res_3 = detector.check("short A")

    assert res_1["is_duplicate"] is False
    assert res_2["is_exact_duplicate"] is False
    assert res_3["is_exact_duplicate"] is True
    assert res_3["is_duplicate"] is True


def test_deterministic_minhash_across_fixed_seeds() -> None:
    """Spec §5 (DuplicateDetector): identical seeds yield identical near-duplicate decisions."""
    docs = [
        _make_long_doc("topic_one", tail_token="a"),
        _make_long_doc("topic_one", tail_token="b"),
        _make_long_doc("topic_two", tail_token="c"),
    ]
    det_a = DuplicateDetector(ngram_size=13, num_hashes=32, jaccard_threshold=0.75, seed=123)
    det_b = DuplicateDetector(ngram_size=13, num_hashes=32, jaccard_threshold=0.75, seed=123)

    results_a = [det_a.check(doc) for doc in docs]
    results_b = [det_b.check(doc) for doc in docs]
    assert results_a == results_b
    assert det_a.summary() == det_b.summary()


@pytest.mark.parametrize(
    ("ngram_size", "num_hashes", "jaccard_threshold"),
    [
        (0, 32, 0.8),
        (-3, 32, 0.8),
        (13, 0, 0.8),
        (13, -4, 0.8),
        (13, 32, 0.0),
        (13, 32, -0.5),
        (13, 32, 1.2),
    ],
)
def test_invalid_parameters_raise_value_error(
    ngram_size: int,
    num_hashes: int,
    jaccard_threshold: float,
) -> None:
    """Spec §5 (DuplicateDetector): invalid n-gram, hash count, or threshold raises ValueError."""
    with pytest.raises(ValueError):
        DuplicateDetector(
            ngram_size=ngram_size,
            num_hashes=num_hashes,
            jaccard_threshold=jaccard_threshold,
        )
