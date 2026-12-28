"""Opt-in live Hugging Face streaming smoke tests for active datasets.

Run explicitly with::

    pytest -m live tests/data/datasets/test_dataset_streaming_smoke.py

Set ``HELION_SMOKE_ALL=1`` to test every enabled YAML in ``configs/data/datasets/``
instead of only the active ``wsd_pretrain.yaml`` mix.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import yaml

from helion.data.datasets.dataset_spec import DatasetSpec
from helion.data.datasets.hf_text_dataset import HfTextDataset

_CONFIGS_DIR = Path(__file__).resolve().parents[3] / "configs" / "data"
_DATASETS_DIR = _CONFIGS_DIR / "datasets"
_WSD_MIX = _CONFIGS_DIR / "mixes" / "wsd_pretrain.yaml"
_SAMPLE_ROWS = 5


def _dataset_names() -> list[str]:
    """Return active WSD dataset names (or all enabled YAMLs when HELION_SMOKE_ALL=1)."""
    if os.environ.get("HELION_SMOKE_ALL") == "1":
        names: list[str] = []
        for path in sorted(_DATASETS_DIR.glob("*.yaml")):
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
            spec = DatasetSpec(**raw)
            if spec.enabled:
                names.append(path.stem)
        return names
    mix = yaml.safe_load(_WSD_MIX.read_text(encoding="utf-8"))
    stable = [str(entry["dataset"]) for entry in mix["stages"]["stable"]]
    cooldown = [str(entry["dataset"]) for entry in mix["stages"]["cooldown"]]
    return stable + cooldown


@pytest.mark.live
@pytest.mark.parametrize("dataset_name", _dataset_names())
def test_dataset_streams_valid_records_live(dataset_name: str) -> None:
    """Verify each active dataset streams non-empty records without Arrow/compression errors."""
    yaml_path = _DATASETS_DIR / f"{dataset_name}.yaml"
    assert yaml_path.is_file(), f"Missing dataset YAML: {yaml_path}"
    dataset = HfTextDataset.from_yaml(yaml_path)
    rows: list[dict[str, object]] = []
    for record in dataset:
        rows.append(record)
        if len(rows) >= _SAMPLE_ROWS:
            break
    assert len(rows) == _SAMPLE_ROWS, f"[{dataset_name}] expected {_SAMPLE_ROWS} rows, got {len(rows)}"  # noqa: E501
    for record in rows:
        text = record.get("text")
        assert isinstance(text, str) and text.strip(), f"[{dataset_name}] empty text record"
        assert record.get("source") == dataset.spec.name
        assert record.get("domain") == dataset.spec.domain
        num_bytes = record.get("num_bytes")
        assert isinstance(num_bytes, int) and num_bytes > 0
