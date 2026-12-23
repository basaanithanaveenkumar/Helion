"""Unit tests for Helion's 13-gram benchmark ContaminationChecker."""

import json
from pathlib import Path

import pytest

from helion.data.quality.contamination_checker import ContaminationChecker


def _benchmark_item(tag: str) -> str:
    """Create a 22-word evaluation prompt guaranteed to yield multiple 13-grams."""
    return " ".join(f"{tag}_eval_token_{idx:02d}" for idx in range(22))


def test_clean_vs_contaminated_overlap_and_summary_rates() -> None:
    """Spec §5 (ContaminationChecker): detects 13-gram benchmark overlap and tracks rates."""
    bench_1 = _benchmark_item("mmlu_physics")
    bench_2 = _benchmark_item("gsm8k_algebra")
    checker = ContaminationChecker(eval_texts=[bench_1, bench_2], ngram_size=13)

    assert checker.summary() == {"total": 0, "contaminated": 0, "contamination_rate": 0.0}

    clean_doc = " ".join(f"pretrain_web_article_{idx:02d}" for idx in range(30))
    leaked_doc = f"Introductory paragraph before leak: {bench_1} and trailing commentary."
    short_doc = "tiny text"

    assert checker.check(clean_doc) is False
    assert checker.check(leaked_doc) is True
    assert checker.check(short_doc) is False

    stats = checker.summary()
    assert set(stats.keys()) == {"total", "contaminated", "contamination_rate"}
    assert stats["total"] == 3
    assert stats["contaminated"] == 1
    assert abs(stats["contamination_rate"] - (1.0 / 3.0)) <= 1e-6


def test_case_and_whitespace_normalization_catches_reformatted_leaks() -> None:
    """Spec §5 (ContaminationChecker): normalized 13-grams catch case/whitespace variants."""
    bench = _benchmark_item("humaneval_python")
    checker = ContaminationChecker(eval_texts=[bench.upper()], ngram_size=13)

    reformatted = "   ".join(bench.lower().split())
    assert checker.check(f"prefix words {reformatted} suffix words") is True


def test_from_files_loads_local_txt_and_jsonl_benchmarks(tmp_path: Path) -> None:
    """Spec §5 (ContaminationChecker): from_files indexes local .txt and .jsonl benchmarks."""
    bench_txt = _benchmark_item("arc_challenge")
    bench_jsonl = _benchmark_item("math_competition")

    txt_path = tmp_path / "eval_a.txt"
    txt_path.write_text(f"{bench_txt}\n", encoding="utf-8")

    jsonl_path = tmp_path / "eval_b.jsonl"
    jsonl_path.write_text(
        json.dumps({"text": bench_jsonl}) + "\n",
        encoding="utf-8",
    )

    checker = ContaminationChecker.from_files([txt_path, jsonl_path], ngram_size=13)
    assert checker.check(f"lead in {bench_txt} lead out") is True
    assert checker.check(f"lead in {bench_jsonl} lead out") is True
    assert checker.check(" ".join(f"unseen_doc_{i}" for i in range(25))) is False


@pytest.mark.parametrize("bad_ngram", [0, -5])
def test_invalid_ngram_size_raises_value_error(bad_ngram: int) -> None:
    """Spec §5 (ContaminationChecker): non-positive ngram_size raises ValueError."""
    with pytest.raises(ValueError):
        ContaminationChecker(eval_texts=["some benchmark text"], ngram_size=bad_ngram)
