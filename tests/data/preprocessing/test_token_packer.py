"""Unit tests for Helion's offline resumable TokenPacker."""

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from helion.core.registry import PROCESSORS
from helion.data.preprocessing.token_packer import TokenPacker
from helion.data.quality.contamination_checker import ContaminationChecker
from helion.data.quality.duplicate_detector import DuplicateDetector
from helion.data.tokenization.bpe_trainer import BpeTrainer
from helion.data.tokenization.helion_tokenizer import HelionTokenizer


def _build_tokenizer(vocab_size: int = 576) -> HelionTokenizer:
    """Train a tiny deterministic HelionTokenizer with the requested vocab_size."""
    corpus = [
        "Helion token packer packs pretraining documents into binary memmap shards.\n" * 10,
        "def pack_tokens(stream):\n    return list(stream)\n" * 10,
    ]
    tok, _ = BpeTrainer(vocab_size=vocab_size, min_frequency=2, seed=42).train(corpus)
    return tok


def _sample_records() -> list[dict[str, Any]]:
    """Build multi-domain records long enough to span multiple packed windows."""
    eng = "Helion token packer packs pretraining documents into binary memmap shards."
    code = "def pack_tokens(stream):\n    return list(stream)"
    return [
        {"text": eng, "domain": "english", "source": "eng_src", "num_bytes": len(eng)},
        {"text": code, "domain": "code", "source": "code_src", "num_bytes": len(code)},
        {"text": eng, "domain": "english", "source": "eng_src", "num_bytes": len(eng)},
    ]


def test_token_packer_registered_in_processors_registry() -> None:
    """Spec §5 (TokenPacker): TokenPacker is registered in PROCESSORS as 'token_packer'."""
    assert "token_packer" in PROCESSORS
    assert PROCESSORS.get("token_packer") is TokenPacker


def test_pack_writes_uint16_shards_meta_eos_separators_and_manifest(tmp_path: Path) -> None:
    """Spec §5 (TokenPacker): writes uint16 .bin + int64 .meta.npy with EOS doc separators."""
    tok = _build_tokenizer(vocab_size=576)
    packer = TokenPacker(tokenizer=tok, seq_len=8, shard_windows=2, seed=42)
    records = _sample_records()

    manifest = packer.pack(records, output_dir=tmp_path, cache_key="run_u16", mix_name="smoke")
    cache_dir = tmp_path / "run_u16"
    manifest_file = cache_dir / "manifest.json"
    assert manifest_file.is_file()
    assert json.loads(manifest_file.read_text(encoding="utf-8")) == manifest

    expected_keys = {
        "cache_key",
        "mix_name",
        "tokenizer_hash",
        "vocab_size",
        "seq_len",
        "dtype",
        "seed",
        "pad_id",
        "eos_id",
        "domain_map",
        "num_windows",
        "per_domain_tokens",
        "per_domain_bytes",
        "shards",
        "duplicate_rate",
        "contamination_rate",
        "complete",
    }
    assert expected_keys.issubset(manifest.keys())
    assert manifest["complete"] is True
    assert manifest["dtype"] == "uint16"
    assert manifest["vocab_size"] == 576
    assert manifest["seq_len"] == 8
    assert manifest["pad_id"] == tok.special_tokens.pad_id
    assert manifest["eos_id"] == tok.special_tokens.eos_id
    assert manifest["num_windows"] >= 3
    assert len(manifest["shards"]) >= 2

    # Per-domain token and byte tracking must cover both input domains.
    assert set(manifest["domain_map"].keys()) == {"english", "code"}
    assert manifest["per_domain_tokens"]["english"] > 0
    assert manifest["per_domain_tokens"]["code"] > 0
    assert manifest["per_domain_bytes"]["english"] > 0
    assert manifest["per_domain_bytes"]["code"] > 0

    # Verify raw binary uint16 token stream contains eos_id separating documents.
    all_tokens: list[int] = []
    total_meta_rows = 0
    for bin_file in sorted(cache_dir.glob("*.bin")):
        arr = np.fromfile(bin_file, dtype=np.uint16)
        assert arr.size % (8 + 1) == 0
        all_tokens.extend(arr.tolist())
    for meta_file in sorted(cache_dir.glob("*.meta.npy")):
        meta = np.load(meta_file)
        assert meta.dtype == np.int64
        assert meta.ndim == 2 and meta.shape[1] == 2
        total_meta_rows += int(meta.shape[0])

    assert total_meta_rows == manifest["num_windows"]
    assert all_tokens.count(tok.special_tokens.eos_id) >= len(records) - 1


def test_pack_selects_uint32_when_vocab_exceeds_65536(tmp_path: Path) -> None:
    """Spec §5 (TokenPacker): selects uint32 when vocab_size > 65536 without ID overflow."""
    tok_large, _ = BpeTrainer(vocab_size=66000, min_frequency=2, seed=7).train(["ab ab cd cd"])
    packer = TokenPacker(tokenizer=tok_large, seq_len=8, shard_windows=4, seed=7)
    records = [
        {"text": "ab cd ab cd", "domain": "english", "source": "s", "num_bytes": 11},
        {"text": "cd ab cd ab", "domain": "english", "source": "s", "num_bytes": 11},
    ]

    manifest = packer.pack(records, output_dir=tmp_path, cache_key="run_u32")
    assert manifest["dtype"] == "uint32"
    assert manifest["eos_id"] == 66000 - 256

    bin_files = sorted((tmp_path / "run_u32").glob("*.bin"))
    assert len(bin_files) >= 1
    raw_u32 = np.fromfile(bin_files[0], dtype=np.uint32)
    assert raw_u32.size == manifest["num_windows"] * (8 + 1)
    assert (66000 - 256) in raw_u32.tolist()


def test_pack_resumability_reuses_valid_complete_cache_without_rewriting(tmp_path: Path) -> None:
    """Spec §5 (TokenPacker): valid complete manifest + checksums skips rewriting shards."""
    tok = _build_tokenizer(vocab_size=576)
    packer = TokenPacker(tokenizer=tok, seq_len=8, shard_windows=4, seed=42)
    records = _sample_records()

    first_manifest = packer.pack(records, output_dir=tmp_path, cache_key="cached_pack")
    cache_dir = tmp_path / "cached_pack"
    shard_files = sorted([*cache_dir.glob("*.bin"), *cache_dir.glob("*.meta.npy")])
    assert len(shard_files) >= 2

    # Backdate mtimes by 30s without altering content/checksums to detect any rewrite.
    backdated_ts = 1_700_000_000.0
    for fpath in shard_files:
        os.utime(fpath, (backdated_ts, backdated_ts))

    second_manifest = packer.pack(records, output_dir=tmp_path, cache_key="cached_pack")
    assert second_manifest == first_manifest
    for fpath in shard_files:
        assert abs(fpath.stat().st_mtime - backdated_ts) < 1.0

    # Corrupting a shard byte invalidates checksum and forces a clean rebuild.
    first_bin = next(cache_dir.glob("*.bin"))
    corrupted = bytearray(first_bin.read_bytes())
    corrupted[0] ^= 0xFF
    first_bin.write_bytes(bytes(corrupted))

    rebuilt_manifest = packer.pack(records, output_dir=tmp_path, cache_key="cached_pack")
    assert rebuilt_manifest["complete"] is True
    assert first_bin.stat().st_mtime > backdated_ts


def test_pack_records_duplicate_and_contamination_rates(tmp_path: Path) -> None:
    """Spec §5 (TokenPacker): integrates DuplicateDetector and ContaminationChecker rates."""
    tok = _build_tokenizer(vocab_size=576)
    packer = TokenPacker(tokenizer=tok, seq_len=8, shard_windows=8, seed=42)

    leak = " ".join(f"benchmark_leak_word_{i:02d}" for i in range(20))
    clean = " ".join(f"clean_unique_article_{i:02d}" for i in range(20))
    records = [
        {"text": clean, "domain": "english", "source": "s", "num_bytes": len(clean)},
        {"text": clean, "domain": "english", "source": "s", "num_bytes": len(clean)},
        {"text": leak, "domain": "english", "source": "s", "num_bytes": len(leak)},
    ]

    dedup = DuplicateDetector(ngram_size=13, num_hashes=32, jaccard_threshold=0.8, seed=42)
    contam = ContaminationChecker(eval_texts=[leak], ngram_size=13)
    manifest = packer.pack(
        records,
        output_dir=tmp_path,
        cache_key="quality_pack",
        duplicate_detector=dedup,
        contamination_checker=contam,
    )
    assert manifest["duplicate_rate"] > 0.0
    assert manifest["contamination_rate"] > 0.0


@pytest.mark.parametrize(("seq_len", "shard_windows"), [(0, 4), (-2, 4), (8, 0), (8, -1)])
def test_invalid_packer_args_raise_value_error(seq_len: int, shard_windows: int) -> None:
    """Spec §5 (TokenPacker): seq_len < 1 or shard_windows < 1 raises ValueError."""
    tok = _build_tokenizer(vocab_size=576)
    with pytest.raises(ValueError):
        TokenPacker(tokenizer=tok, seq_len=seq_len, shard_windows=shard_windows)
