"""Unit tests for Helion's memmap-backed PackedTokenDataset."""

from pathlib import Path

import pytest
import torch

from helion.core.registry import DATASETS
from helion.data.datasets.packed_token_dataset import PackedTokenDataset
from helion.data.preprocessing.token_packer import TokenPacker
from helion.data.tokenization.bpe_trainer import BpeTrainer


def test_packed_tokens_registered_in_datasets_registry() -> None:
    """Spec §5 (PackedTokenDataset): registered in DATASETS under 'packed_tokens'."""
    assert "packed_tokens" in DATASETS
    assert DATASETS.get("packed_tokens") is PackedTokenDataset


def test_shapes_dtypes_next_token_shift_and_eos_pad_loss_mask(tmp_path: Path) -> None:
    """Spec §4 & §5 (PackedTokenDataset): labels shift input_ids; EOS=1.0 and PAD=0.0."""
    corpus = ["Helion memmap packed dataset unit test text with multiple words.\n" * 10]
    tok, _ = BpeTrainer(vocab_size=576, min_frequency=2, seed=42).train(corpus)

    # Use seq_len=12 and 3 short documents so we get EOS separators + trailing PAD tokens.
    packer = TokenPacker(tokenizer=tok, seq_len=12, shard_windows=2, seed=42)
    records = [
        {"text": "Helion memmap packed", "domain": "english", "source": "a", "num_bytes": 20},
        {"text": "dataset unit test", "domain": "code", "source": "b", "num_bytes": 17},
        {"text": "multiple words", "domain": "english", "source": "a", "num_bytes": 14},
    ]
    manifest = packer.pack(records, output_dir=tmp_path, cache_key="ds_u16")

    ds = PackedTokenDataset(tmp_path / "ds_u16")
    assert len(ds) == manifest["num_windows"]
    assert ds.seq_len == 12
    assert ds.pad_id == tok.special_tokens.pad_id
    assert ds.eos_id == tok.special_tokens.eos_id
    assert ds.pad_id != ds.eos_id

    saw_eos_label = False
    for idx in range(len(ds)):
        item = ds[idx]
        assert set(item.keys()) == {
            "input_ids",
            "labels",
            "loss_mask",
            "domain_id",
            "num_bytes",
        }
        assert item["input_ids"].shape == (12,) and item["input_ids"].dtype == torch.int64
        assert item["labels"].shape == (12,) and item["labels"].dtype == torch.int64
        assert item["loss_mask"].shape == (12,) and item["loss_mask"].dtype == torch.float32
        assert item["domain_id"].shape == () and item["domain_id"].dtype == torch.int64
        assert item["num_bytes"].shape == () and item["num_bytes"].dtype == torch.int64

        # Next-token shift inside each (seq_len + 1) window.
        assert torch.equal(item["input_ids"][1:], item["labels"][:-1])

        # Exact loss_mask rule: 0.0 on pad_id, 1.0 everywhere else (including eos_id).
        expected_mask = (item["labels"] != ds.pad_id).to(torch.float32)
        assert torch.equal(item["loss_mask"], expected_mask)

        eos_positions = item["labels"] == ds.eos_id
        if eos_positions.any():
            saw_eos_label = True
            assert torch.all(item["loss_mask"][eos_positions] == 1.0)

    assert saw_eos_label


def test_reads_uint32_shards_without_id_truncation(tmp_path: Path) -> None:
    """Spec §5 (PackedTokenDataset): reads uint32 shards preserving token IDs >= 65536."""
    tok_large, _ = BpeTrainer(vocab_size=66000, min_frequency=2, seed=11).train(["ab ab"])
    packer = TokenPacker(tokenizer=tok_large, seq_len=8, shard_windows=2, seed=11)
    records = [
        {"text": "ab ab", "domain": "english", "source": "s", "num_bytes": 5},
        {"text": "ab ab", "domain": "english", "source": "s", "num_bytes": 5},
    ]
    packer.pack(records, output_dir=tmp_path, cache_key="ds_u32")

    ds = PackedTokenDataset(tmp_path / "ds_u32")
    assert len(ds) >= 1
    all_ids = torch.cat([ds[i]["labels"] for i in range(len(ds))])
    assert (all_ids == 66000 - 256).any()


def test_out_of_bounds_and_missing_cache_dir_errors(tmp_path: Path) -> None:
    """Spec §5 (PackedTokenDataset): missing manifest or out-of-range index raises error."""
    with pytest.raises((FileNotFoundError, ValueError)):
        PackedTokenDataset(tmp_path / "nonexistent_cache")

    tok, _ = BpeTrainer(vocab_size=576, min_frequency=2, seed=1).train(["hello world " * 8])
    packer = TokenPacker(tokenizer=tok, seq_len=6, shard_windows=4, seed=1)
    packer.pack(
        [{"text": "hello world", "domain": "english", "source": "s", "num_bytes": 11}],
        output_dir=tmp_path,
        cache_key="small_ds",
    )
    ds = PackedTokenDataset(tmp_path / "small_ds")
    with pytest.raises(IndexError):
        _ = ds[len(ds)]
