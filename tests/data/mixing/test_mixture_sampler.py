"""Unit tests for Helion's deterministic two-stage MixtureSampler."""

from pathlib import Path
from typing import Any

import pytest
import yaml

from helion.data.mixing.mixture_sampler import MixtureSampler

MIXES_DIR = Path(__file__).resolve().parents[3] / "configs" / "data" / "mixes"


def _make_docs(prefix: str, domain: str, count: int = 500) -> list[dict[str, Any]]:
    """Create deterministic in-memory document records for mixture sampling tests."""
    return [
        {
            "text": f"{prefix}_{idx}",
            "domain": domain,
            "source": prefix,
            "num_bytes": len(f"{prefix}_{idx}"),
        }
        for idx in range(count)
    ]


def test_deterministic_seeding_and_empirical_weights() -> None:
    """Spec §5 (MixtureSampler): fixed seed reproduces exact stream matching target weights."""
    eng = _make_docs("eng", "english", count=600)
    code = _make_docs("code", "code", count=600)

    sampler_a = MixtureSampler(
        stable_sources=[("eng", eng, 0.75), ("code", code, 0.25)],
        total_records=400,
        seed=42,
    )
    sampler_b = MixtureSampler(
        stable_sources=[("eng", eng, 0.75), ("code", code, 0.25)],
        total_records=400,
        seed=42,
    )
    sampler_c = MixtureSampler(
        stable_sources=[("eng", eng, 0.75), ("code", code, 0.25)],
        total_records=400,
        seed=7,
    )

    out_a = list(sampler_a)
    out_b = list(sampler_b)
    out_c = list(sampler_c)

    assert len(out_a) == 400
    assert out_a == out_b
    assert [r["text"] for r in out_a] != [r["text"] for r in out_c]

    eng_ratio = sum(1 for r in out_a if r["source"] == "eng") / 400.0
    # Binomial 400-draw std is ~0.0216; 0.07 tolerance avoids any false flake on seed=42.
    assert abs(eng_ratio - 0.75) <= 0.07


def test_two_stage_anneal_switching_at_fraction_threshold() -> None:
    """Spec §5 (MixtureSampler): switches from stable_sources to anneal_sources at threshold."""
    stable_1 = _make_docs("web_a", "english", count=200)
    stable_2 = _make_docs("web_b", "english", count=200)
    anneal_1 = _make_docs("math_hq", "math", count=200)
    anneal_2 = _make_docs("code_hq", "code", count=200)

    sampler = MixtureSampler(
        stable_sources=[("web_a", stable_1, 0.6), ("web_b", stable_2, 0.4)],
        anneal_sources=[("math_hq", anneal_1, 0.7), ("code_hq", anneal_2, 0.3)],
        anneal_start_fraction=0.80,
        total_records=100,
        seed=19,
    )
    records = list(sampler)
    assert len(records) == 100

    stable_phase = {r["source"] for r in records[:80]}
    anneal_phase = {r["source"] for r in records[80:]}
    assert stable_phase.issubset({"web_a", "web_b"})
    assert anneal_phase.issubset({"math_hq", "code_hq"})
    assert len(anneal_phase) >= 1


@pytest.mark.parametrize(
    ("stable_weights", "anneal_weights"),
    [
        ([], None),
        ([0.5, 0.4], None),  # sum 0.9 != 1.0
        ([0.6, 0.4001], None),  # sum off by 1e-4 > 1e-6
        ([1.2, -0.2], None),  # negative weight
        ([0.5, 0.5], [0.7, 0.2]),  # anneal sum 0.9 != 1.0
    ],
)
def test_invalid_weights_raise_value_error(
    stable_weights: list[float],
    anneal_weights: list[float] | None,
) -> None:
    """Spec §5 (MixtureSampler): weights not summing to 1.0 within 1e-6 raise ValueError."""
    docs = _make_docs("d", "english", count=10)
    stable = [(f"s{i}", docs, w) for i, w in enumerate(stable_weights)]
    anneal = (
        [(f"a{i}", docs, w) for i, w in enumerate(anneal_weights)]
        if anneal_weights is not None
        else None
    )
    with pytest.raises(ValueError):
        MixtureSampler(stable_sources=stable, anneal_sources=anneal, total_records=20)


def test_pretrain_mix_yaml_stage_weights_sum_to_one() -> None:
    """Spec §5 (M1 Mix YAMLs): configs/data/mixes/*.yaml define valid normalized stage mixes."""
    mix_files = sorted(MIXES_DIR.glob("*.yaml"))
    assert len(mix_files) >= 1

    for mix_file in mix_files:
        cfg = yaml.safe_load(mix_file.read_text(encoding="utf-8"))
        stages = cfg["stages"]
        for stage_name, entries in stages.items():
            if cfg.get("mode") == "full":
                assert all(float(item["fraction"]) == 1.0 for item in entries), (
                    f"{mix_file.name}:{stage_name} full mode requires fraction=1.0"
                )
                continue
            if cfg.get("mode") in ("mini", "smoke"):
                assert all(0.0 < float(item["fraction"]) <= 1.0 for item in entries), (
                    f"{mix_file.name}:{stage_name} {cfg.get('mode')} mode requires "
                    "0 < fraction <= 1.0"
                )
                continue
            weight_sum = sum(float(item["weight"]) for item in entries)
            # Mix config stage weights must sum to 1.0 within MixtureSampler's 1e-6 tolerance.
            assert abs(weight_sum - 1.0) <= 1e-6, f"{mix_file.name}:{stage_name} sum={weight_sum}"
