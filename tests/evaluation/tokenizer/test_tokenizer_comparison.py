"""Fast CPU unit tests for Helion's Stage 1 TokenizerComparison study."""

import json
from pathlib import Path

import pytest

from helion.core.errors import UnknownTypeError
from helion.evaluation.tokenizer.tokenizer_comparison import TokenizerComparison


def test_run_writes_reports_plot_and_returns_exact_contract_schema(tmp_path: Path) -> None:
    """Spec §4 & §5 (TokenizerComparison): writes report.json, report.md, and PNG with schema."""
    train_texts = [
        "Helion trains modular transformers on clean open text and reasoning traces.\n" * 15,
        "def forward_block(tokens, mask):\n    return tokens + mask\n" * 15,
        "Theorem: for every integer n >= 1, sum_{k=1}^n k = n * (n + 1) / 2.\n" * 15,
    ]
    held_out = {
        "english": ["Helion trains modular transformers on open text."],
        "code": ["def forward_block(tokens):\n    return tokens\n"],
        "math": ["Theorem: sum_{k=1}^n k = n * (n + 1) / 2."],
    }

    study = TokenizerComparison(
        vocab_sizes=[512, 640],
        tokenizer_type="bpe",
        seed=42,
        min_frequency=2,
        rare_threshold=3,
        min_gain=0.02,
        target_model_dim=128,
        target_total_params=10_000_000,
    )
    report = study.run(train_texts=train_texts, held_out_by_domain=held_out, output_dir=tmp_path)

    report_json = tmp_path / "report.json"
    report_md = tmp_path / "report.md"
    plot_png = tmp_path / "tokenizer_comparison.png"
    assert report_json.is_file() and report_json.stat().st_size > 0
    assert report_md.is_file() and report_md.stat().st_size > 0
    assert plot_png.is_file() and plot_png.stat().st_size > 0

    saved = json.loads(report_json.read_text(encoding="utf-8"))
    assert saved == report
    assert set(report.keys()) == {
        "tokenizer_type",
        "seed",
        "results",
        "kept_vocab_sizes",
        "dropped_vocab_sizes",
    }
    assert report["tokenizer_type"] == "bpe"
    assert report["seed"] == 42
    assert len(report["results"]) == 2

    required_entry_keys = {
        "vocab_size",
        "bytes_per_token",
        "bytes_per_token_by_domain",
        "rare_token_fraction",
        "embedding_param_overhead_pct",
        "unfilled_slots",
        "kept",
        "drop_reason",
    }
    for entry in report["results"]:
        assert required_entry_keys.issubset(entry.keys())
        assert entry["bytes_per_token"] > 0.0
        assert set(entry["bytes_per_token_by_domain"].keys()) == {"english", "code", "math"}
        assert 0.0 <= entry["rare_token_fraction"] <= 1.0


def test_drop_rule_drops_larger_vocab_when_gain_is_below_min_gain(tmp_path: Path) -> None:
    """Spec §5 (TokenizerComparison): drops larger vocab size when compression gain < min_gain."""
    # At V=560 (304 regular slots: 256 bytes + 48 merges), all merges on tiny_train are exhausted,
    # so V=640 achieves 0% compression gain over V=560 (< min_gain=0.02) and must be dropped.
    tiny_train = ["ab ab cd cd\n" * 4]
    tiny_eval = {"english": ["ab cd ab cd"]}

    study = TokenizerComparison(vocab_sizes=[560, 640], min_gain=0.02, seed=7)
    report = study.run(train_texts=tiny_train, held_out_by_domain=tiny_eval, output_dir=tmp_path)

    assert 560 in report["kept_vocab_sizes"]
    assert 640 in report["dropped_vocab_sizes"]

    entry_640 = next(r for r in report["results"] if r["vocab_size"] == 640)
    assert entry_640["kept"] is False
    assert isinstance(entry_640["drop_reason"], str) and len(entry_640["drop_reason"]) > 0


def test_super_bpe_comparison_runs_on_small_vocab_sizes(tmp_path: Path) -> None:
    """Spec §5 (TokenizerComparison): supports super_bpe tokenizer_type cleanly on CPU."""
    train_texts = ["in the morning we study tokenizers and models\n" * 20]
    held_out = {"english": ["in the morning we study tokenizers"]}

    study = TokenizerComparison(
        vocab_sizes=[512, 576],
        tokenizer_type="super_bpe",
        min_gain=0.0,
        seed=42,
    )
    report = study.run(train_texts=train_texts, held_out_by_domain=held_out, output_dir=tmp_path)
    assert report["tokenizer_type"] == "super_bpe"
    assert [r["vocab_size"] for r in report["results"]] == [512, 576]


def test_invalid_vocab_sizes_or_unknown_tokenizer_type_raises_error(tmp_path: Path) -> None:
    """Spec §5 (TokenizerComparison): rejects empty/sub-512 vocab_sizes or unknown types."""
    with pytest.raises(ValueError):
        TokenizerComparison(vocab_sizes=[])

    with pytest.raises(ValueError):
        TokenizerComparison(vocab_sizes=[256, 512])

    with pytest.raises((UnknownTypeError, ValueError)):
        bad = TokenizerComparison(vocab_sizes=[512], tokenizer_type="nonexistent_tok")
        bad.run(
            train_texts=["hello world"],
            held_out_by_domain={"english": ["hello"]},
            output_dir=tmp_path,
        )
