"""Blind unit and integration tests for StratifiedDomainMixer (Section 10)."""

import math
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
import yaml

from helion.core.errors import ConfigSchemaError
from helion.core.registry import LOADERS
from helion.data.mixing import StratifiedDomainMixer
from helion.data.mixing.stratified_domain_mixer import (
    DEFAULT_DOMAIN_TARGETS,
    MACRO_DOMAIN_MAP,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
STRATIFIED_MIX_YAML = (
    REPO_ROOT / "configs" / "data" / "mixes" / "sft_stratified_commercial_clean.yaml"
)
DATASETS_DIR = REPO_ROOT / "configs" / "data" / "datasets"


def _make_source(name: str, macro: str, count: int = 50) -> list[dict[str, Any]]:
    """Build a finite list of tagged records for deterministic mixer tests."""
    return [{"source": name, "macro": macro, "idx": i} for i in range(count)]


def _standard_sources(count: int = 50) -> list[tuple[str, list[dict[str, Any]], float, str]]:
    """Create 40% English / 15% Math / 45% Code sources spanning multiple granular domains."""
    return [
        ("eng_a", _make_source("eng_a", "english", count), 0.25, "english"),
        ("eng_b", _make_source("eng_b", "english", count), 0.15, "reasoning"),
        ("math_a", _make_source("math_a", "math", count), 0.10, "math"),
        ("math_b", _make_source("math_b", "math", count), 0.05, "stem"),
        ("code_a", _make_source("code_a", "code", count), 0.30, "code"),
        ("code_b", _make_source("code_b", "code", count), 0.15, "agentic"),
    ]


def test_registry_and_constants() -> None:
    """StratifiedDomainMixer is registered in LOADERS with expected defaults and 14 domains."""
    assert "stratified_domain_mixer" in LOADERS
    assert LOADERS.get("stratified_domain_mixer") is StratifiedDomainMixer
    assert DEFAULT_DOMAIN_TARGETS == {"english": 0.40, "math": 0.15, "code": 0.45}

    expected_map = {
        "english": "english",
        "reasoning": "english",
        "safety": "english",
        "science": "english",
        "medical": "english",
        "finance": "english",
        "multilingual": "english",
        "rag": "english",
        "tables": "english",
        "math": "math",
        "stem": "math",
        "code": "code",
        "sql": "code",
        "agentic": "code",
    }
    assert len(expected_map) == 14
    for raw_domain, macro in expected_map.items():
        assert MACRO_DOMAIN_MAP[raw_domain] == macro


@pytest.mark.parametrize(
    "bad_sources,domain_targets",
    [
        ([], None),
        ([("a", [{"x": 1}], 1.0, "unknown_domain")], None),
        ([("a", [{"x": 1}], 0.0, "english")], None),
        ([("a", [{"x": 1}], -0.5, "english"), ("b", [{"x": 2}], 1.5, "code")], None),
        ([("a", [{"x": 1}], math.nan, "english")], None),
        ([("a", [{"x": 1}], math.inf, "english")], None),
        ([("a", [{"x": 1}], True, "english")], None),
        ([("a", [{"x": 1}], "0.5", "english"), ("b", [{"x": 2}], "0.5", "code")], None),
        ([("a", [{"x": 1}], 0.4, "english"), ("b", [{"x": 2}], 0.4, "code")], None),
        (
            [
                ("e", [{"x": 1}], 0.40, "english"),
                ("m", [{"x": 2}], 0.15, "math"),
                ("c", [{"x": 3}], 0.45, "code"),
            ],
            {"english": 0.50, "math": 0.15, "code": 0.45},
        ),
        (
            [
                ("e", [{"x": 1}], 0.50, "english"),
                ("m", [{"x": 2}], 0.15, "math"),
                ("c", [{"x": 3}], 0.35, "code"),
            ],
            {"english": 0.40, "math": 0.15, "code": 0.45},
        ),
    ],
)
def test_validation_errors_raise_config_schema_error(
    bad_sources: list[Any], domain_targets: dict[str, float] | None
) -> None:
    """Invalid sources, weights, unknown domains, or mismatched targets raise ConfigSchemaError."""
    with pytest.raises(ConfigSchemaError):
        StratifiedDomainMixer(bad_sources, domain_targets=domain_targets)


def test_total_records_negative_and_zero() -> None:
    """Negative total_records raises ValueError; total_records=0 yields empty list."""
    with pytest.raises(ValueError):
        StratifiedDomainMixer(_standard_sources(), total_records=-1)

    mixer_zero = StratifiedDomainMixer(_standard_sources(), total_records=0)
    assert list(mixer_zero) == []


@pytest.mark.parametrize("n_draws", [100, 1000])
def test_deficit_interleaving_exact_balance_and_20_sample_window_smoothness(
    n_draws: int,
) -> None:
    """Deficit interleaving achieves exact 40/15/45 balance and +/-1 smoothness per 20-window."""
    mixer = StratifiedDomainMixer(
        _standard_sources(count=200),
        domain_targets={"english": 0.40, "math": 0.15, "code": 0.45},
        seed=42,
        total_records=n_draws,
    )
    records = list(mixer)
    assert len(records) == n_draws

    counts = Counter(rec["macro"] for rec in records)
    assert counts["english"] == int(round(0.40 * n_draws))
    assert counts["math"] == int(round(0.15 * n_draws))
    assert counts["code"] == int(round(0.45 * n_draws))

    window = 20
    for start in range(0, n_draws - window + 1):
        win_counts = Counter(rec["macro"] for rec in records[start : start + window])
        assert abs(win_counts["english"] - 8) <= 1, f"Window {start}: {win_counts}"
        assert abs(win_counts["math"] - 3) <= 1, f"Window {start}: {win_counts}"
        assert abs(win_counts["code"] - 9) <= 1, f"Window {start}: {win_counts}"


def test_deterministic_repeatability_for_identical_seed() -> None:
    """Two mixers with identical seed and inputs emit the exact same sequence."""
    seq1 = list(StratifiedDomainMixer(_standard_sources(), seed=123, total_records=100))
    seq2 = list(StratifiedDomainMixer(_standard_sources(), seed=123, total_records=100))
    assert seq1 == seq2


def test_permanently_empty_source_and_finite_restart() -> None:
    """Mixer handles permanently empty sources gracefully and restarts finite iterables."""
    sources = [
        ("empty_eng", [], 0.40, "english"),
        ("tiny_math", [{"macro": "math", "id": 0}, {"macro": "math", "id": 1}], 0.15, "math"),
        ("tiny_code", [{"macro": "code", "id": 0}, {"macro": "code", "id": 1}], 0.45, "code"),
    ]
    mixer = StratifiedDomainMixer(sources, seed=7, total_records=30)
    records = list(mixer)
    assert len(records) == 30
    assert all(rec["macro"] in {"math", "code"} for rec in records)
    # Finite 2-item iterables must have been restarted multiple times.
    assert sum(1 for rec in records if rec["macro"] == "math") > 2
    assert sum(1 for rec in records if rec["macro"] == "code") > 2


def test_stratified_commercial_clean_yaml_contract() -> None:
    """sft_stratified_commercial_clean.yaml meets domain, compliance, and weight sum contracts."""
    assert STRATIFIED_MIX_YAML.is_file(), f"Missing {STRATIFIED_MIX_YAML}"

    with STRATIFIED_MIX_YAML.open("r", encoding="utf-8") as fh:
        mix_cfg = yaml.safe_load(fh)

    assert mix_cfg["domain_targets"] == {"english": 0.40, "math": 0.15, "code": 0.45}
    assert mix_cfg["prompt_template"] == "auto"

    datasets_entries = mix_cfg["stages"]["stable"]
    assert len(datasets_entries) > 0, "Mix YAML must list at least one dataset"

    macro_weights: dict[str, float] = {"english": 0.0, "math": 0.0, "code": 0.0}
    total_weight = 0.0

    for entry in datasets_entries:
        ds_name = entry.get("dataset") or entry.get("name")
        assert isinstance(ds_name, str) and ds_name
        ds_yaml = DATASETS_DIR / f"{ds_name}.yaml"
        assert ds_yaml.is_file(), f"Referenced dataset YAML missing: {ds_yaml}"

        with ds_yaml.open("r", encoding="utf-8") as dfh:
            ds_cfg = yaml.safe_load(dfh)

        assert ds_cfg.get("enabled") is True, f"{ds_name} must have enabled: true"
        assert ds_cfg.get("requires_hf_token") is False, (
            f"{ds_name} must have requires_hf_token: false"
        )
        assert ds_cfg.get("compliance_tier") in {"clean", "filter_rows"}, (
            f"{ds_name} has invalid compliance_tier={ds_cfg.get('compliance_tier')!r}"
        )

        raw_domain = ds_cfg.get("domain") or entry.get("domain")
        assert raw_domain in MACRO_DOMAIN_MAP, (
            f"{ds_name} has unmapped domain={raw_domain!r}"
        )
        macro = MACRO_DOMAIN_MAP[raw_domain]
        weight = float(entry["weight"])
        macro_weights[macro] += weight
        total_weight += weight

    assert abs(macro_weights["english"] - 0.40) <= 1e-6
    assert abs(macro_weights["math"] - 0.15) <= 1e-6
    assert abs(macro_weights["code"] - 0.45) <= 1e-6
    assert abs(total_weight - 1.00) <= 1e-6
