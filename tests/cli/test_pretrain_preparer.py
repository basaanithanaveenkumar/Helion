"""Unit tests for equal-domain validation budget collection in PretrainPreparer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from helion.cli.pretrain_preparer import PretrainPreparer
from helion.data.datasets.hf_text_dataset import HfTextDataset


class _FakeTokenizer:
    def encode(self, text: str) -> list[int]:
        return [1] * len(text.split())


def test_collect_equal_domain_val_splits_budget_equally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validation total_tokens is divided equally across english, code, and math domains."""
    ds_dir = tmp_path / "datasets"
    ds_dir.mkdir()
    for name in ("en_a", "code_a", "math_a"):
        (ds_dir / f"{name}.yaml").write_text(f"name: {name}\n", encoding="utf-8")

    def _fake_from_yaml(path: Path, policy: Any = None) -> list[dict[str, Any]]:
        name = path.stem
        return [
            {"text": " ".join(["tok"] * 50), "domain": name, "source": name, "num_bytes": 200}
            for _ in range(200)
        ]

    monkeypatch.setattr(HfTextDataset, "from_yaml", staticmethod(_fake_from_yaml))
    mix = {
        "validation": {
            "held_out_fraction": 0.5,
            "total_tokens": 300,
            "equal_domain_split": True,
            "sources": [
                {"dataset": "en_a", "domain": "english"},
                {"dataset": "code_a", "domain": "code"},
                {"dataset": "math_a", "domain": "math"},
            ],
        }
    }
    mix_path = tmp_path / "mix.yaml"
    mix_path.write_text(yaml.safe_dump(mix), encoding="utf-8")

    preparer = PretrainPreparer(
        train_cache_dir=tmp_path / "train",
        val_cache_dir=tmp_path / "val",
        data_mix_path=mix_path,
        datasets_dir=ds_dir,
    )
    records = preparer._collect_equal_domain_val(mix["validation"], _FakeTokenizer())  # type: ignore[arg-type]
    counts: dict[str, int] = {}
    for rec in records:
        counts[rec["domain"]] = counts.get(rec["domain"], 0) + len(rec["text"].split())
    assert counts == {"english": 100, "code": 100, "math": 100}


def test_wsd_pretrain_yaml_configures_12_5m_equal_domain_val() -> None:
    """wsd_pretrain.yaml requests 12.5M tokens split equally across english/code/math."""
    mix = yaml.safe_load(Path("configs/data/mixes/wsd_pretrain.yaml").read_text(encoding="utf-8"))
    val_cfg = mix["validation"]
    assert val_cfg["total_tokens"] == 12_500_000
    assert val_cfg["equal_domain_split"] is True
    assert set(val_cfg["domains"]) == {"english", "code", "math"}
