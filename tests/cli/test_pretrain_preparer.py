"""Offline unit tests for PretrainPreparer cache reuse and automatic packing."""

from pathlib import Path
from typing import Any

import pytest

from helion.cli.pretrain_preparer import PretrainPreparer


def test_ensure_ready_reuses_existing_manifests_without_restreaming(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When train and val manifests already exist, PretrainPreparer never re-streams data."""
    train_dir = tmp_path / "train"
    val_dir = tmp_path / "val"
    train_dir.mkdir()
    val_dir.mkdir()
    (train_dir / "manifest.json").write_text("{}", encoding="utf-8")
    (val_dir / "manifest.json").write_text("{}", encoding="utf-8")

    prep = PretrainPreparer(train_cache_dir=train_dir, val_cache_dir=val_dir)

    def _boom() -> Any:
        raise AssertionError("Should not stream records when manifests exist.")

    monkeypatch.setattr(prep, "_collect_records", _boom)
    prep.ensure_ready()


def test_ensure_ready_raises_when_frozen_tokenizer_missing(tmp_path: Path) -> None:
    """Pretraining never trains a tokenizer automatically when tokenizer_path is missing."""
    prep = PretrainPreparer(
        train_cache_dir=tmp_path / "train",
        tokenizer_path=tmp_path / "missing_tokenizer.json",
    )
    with pytest.raises(FileNotFoundError, match="never trains a tokenizer automatically"):
        prep.ensure_ready()
