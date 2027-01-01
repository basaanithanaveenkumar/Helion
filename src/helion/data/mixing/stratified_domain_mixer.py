"""Stratified deficit-interleaved mixer balancing English, Math, and Code domains."""

import math
import random
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import yaml

from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.core.registry import LOADERS
from helion.data.datasets.hf_text_dataset import HfTextDataset
from helion.data.licensing.license_policy import LicensePolicy

MACRO_DOMAIN_ORDER: tuple[str, ...] = ("english", "math", "code")
MACRO_DOMAIN_MAP: dict[str, str] = {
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
DEFAULT_DOMAIN_TARGETS: dict[str, float] = {
    "english": 0.40,
    "math": 0.15,
    "code": 0.45,
}
_WEIGHT_TOL = 1e-6


def map_macro_domain(raw_domain: str) -> str:
    """Map a granular SFT dataset domain tag to ``english``, ``math``, or ``code``."""
    norm = raw_domain.strip().lower()
    macro = MACRO_DOMAIN_MAP.get(norm)
    if macro is None:
        known = sorted(MACRO_DOMAIN_MAP)
        raise ConfigSchemaError(f"Unknown SFT domain '{raw_domain}'. Known: {known}")
    return macro


@LOADERS.register("stratified_domain_mixer")
class StratifiedDomainMixer:
    """Interleaves SFT streams via cumulative deficit so macro domains stay stratified."""

    def __init__(
        self,
        sources: list[tuple[str, Iterable[dict[str, Any]], float, str]],
        domain_targets: dict[str, float] | None = None,
        seed: int = 42,
        total_records: int | None = None,
    ) -> None:
        """Validate source weights and macro-domain targets before initializing counters."""
        if not sources:
            raise ConfigSchemaError("StratifiedDomainMixer requires at least one source.")
        if total_records is not None and total_records < 0:
            raise ValueError(f"total_records must be >= 0, got {total_records}.")
        self.sources: list[tuple[str, Iterable[dict[str, Any]], float, str]] = list(sources)
        self.seed = seed
        self.total_records = total_records
        grouped, macro_sums = self._validate_and_group(self.sources)
        self._grouped = grouped
        self.domain_targets = self._resolve_targets(domain_targets, macro_sums)
        self.domain_counts: dict[str, int] = dict.fromkeys(self.domain_targets, 0)

    @staticmethod
    def _validate_and_group(
        sources: list[tuple[str, Iterable[dict[str, Any]], float, str]],
    ) -> tuple[dict[str, list[tuple[str, Iterable[dict[str, Any]], float]]], dict[str, float]]:
        """Validate positive finite weights summing to 1.0 and bucket by macro domain."""
        grouped: dict[str, list[tuple[str, Iterable[dict[str, Any]], float]]] = {}
        macro_sums: dict[str, float] = {}
        total_weight = 0.0
        for name, iterable, weight, raw_domain in sources:
            if isinstance(weight, bool) or not isinstance(weight, (int, float)):
                raise ConfigSchemaError(f"Weight for '{name}' must be numeric, got {weight!r}.")
            w = float(weight)
            if not math.isfinite(w) or w <= 0.0:
                raise ConfigSchemaError(f"Weight for '{name}' must be finite > 0, got {w!r}.")
            macro = map_macro_domain(raw_domain)
            grouped.setdefault(macro, []).append((name, iterable, w))
            macro_sums[macro] = macro_sums.get(macro, 0.0) + w
            total_weight += w
        if abs(total_weight - 1.0) > _WEIGHT_TOL:
            raise ConfigSchemaError(
                f"Source weights must sum to 1.0 (+/-{_WEIGHT_TOL}), got {total_weight:.8f}."
            )
        return grouped, macro_sums

    @staticmethod
    def _resolve_targets(
        domain_targets: dict[str, float] | None, macro_sums: dict[str, float]
    ) -> dict[str, float]:
        """Verify explicit macro targets match source weight sums (or infer from sums)."""
        if domain_targets is None:
            return {d: macro_sums[d] for d in MACRO_DOMAIN_ORDER if d in macro_sums}
        targets: dict[str, float] = {}
        for dom, raw_t in domain_targets.items():
            norm = str(dom).strip().lower()
            if norm not in MACRO_DOMAIN_ORDER:
                raise ConfigSchemaError(f"Unknown macro domain target '{dom}'.")
            if isinstance(raw_t, bool) or not isinstance(raw_t, (int, float)):
                raise ConfigSchemaError(f"Target for '{norm}' must be numeric, got {raw_t!r}.")
            val = float(raw_t)
            if not math.isfinite(val) or val < 0.0:
                raise ConfigSchemaError(f"Target for '{norm}' must be finite >= 0, got {val!r}.")
            targets[norm] = val
        target_sum = sum(targets.values())
        if abs(target_sum - 1.0) > _WEIGHT_TOL:
            raise ConfigSchemaError(
                f"domain_targets must sum to 1.0 (+/-{_WEIGHT_TOL}), got {target_sum:.8f}."
            )
        for dom, target in targets.items():
            actual = macro_sums.get(dom, 0.0)
            if abs(actual - target) > _WEIGHT_TOL:
                raise ConfigSchemaError(
                    f"Macro domain '{dom}' weights sum to {actual:.6f}, expected {target:.6f}."
                )
        extra = set(macro_sums) - set(targets)
        if extra:
            raise ConfigSchemaError(f"Sources present for untargeted domains: {sorted(extra)}.")
        return {d: targets[d] for d in MACRO_DOMAIN_ORDER if d in targets}

    @classmethod
    def from_yaml(
        cls,
        path: str | Path,
        datasets_dir: str | Path = "configs/data/datasets",
        policy: LicensePolicy | None = None,
        total_records: int | None = None,
    ) -> "StratifiedDomainMixer":
        """Load a stratified SFT mix YAML and build validated ``HfTextDataset`` streams."""
        yaml_path = Path(path)
        if not yaml_path.is_file():
            raise FileNotFoundError(f"Mix YAML not found: {yaml_path}")
        raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ConfigSchemaError(f"Mix YAML must be a mapping: {yaml_path}")
        stages = raw.get("stages")
        if not isinstance(stages, dict):
            raise ConfigSchemaError(f"Mix YAML must define mapping 'stages': {yaml_path}")
        entries = stages.get("stable")
        if not isinstance(entries, list) or not entries:
            raise ConfigSchemaError(f"Mix YAML must define non-empty 'stages.stable': {yaml_path}")
        default_tpl = raw.get("prompt_template")
        seed = int(raw.get("seed", 42))
        targets = raw.get("domain_targets")
        ds_dir = Path(datasets_dir)
        sources: list[tuple[str, Iterable[dict[str, Any]], float, str]] = []
        for entry in entries:
            if not isinstance(entry, dict) or "dataset" not in entry or "weight" not in entry:
                raise ConfigSchemaError(f"Invalid mix entry in {yaml_path}: {entry!r}")
            ds_name = str(entry["dataset"]).strip()
            ds_path = ds_dir / f"{ds_name}.yaml"
            if not ds_path.is_file():
                raise FileNotFoundError(f"Dataset YAML not found: {ds_path}")
            ds_raw = yaml.safe_load(ds_path.read_text(encoding="utf-8"))
            if not isinstance(ds_raw, dict):
                raise ConfigSchemaError(f"Dataset YAML must be a mapping: {ds_path}")
            if default_tpl is not None and not ds_raw.get("prompt_template"):
                ds_raw["prompt_template"] = default_tpl
            spec_keys = set(HfTextDataset._SPEC_KEYS)
            kwargs = {k: v for k, v in ds_raw.items() if k in spec_keys}
            ds = HfTextDataset(**kwargs, policy=policy)
            sources.append((ds_name, ds, float(entry["weight"]), ds.spec.domain))
        return cls(
            sources=sources,
            domain_targets=targets,
            seed=seed,
            total_records=total_records,
        )

    def _draw_from_domain(
        self,
        rng: random.Random,
        pool: list[tuple[str, Iterable[dict[str, Any]], Iterator[dict[str, Any]], float]],
    ) -> dict[str, Any] | None:
        """Draw one record by sub-weight inside a macro domain, dropping empty iterables."""
        while pool:
            weights = [entry[3] for entry in pool]
            idx = rng.choices(range(len(pool)), weights=weights, k=1)[0]
            name, iterable, iterator, weight = pool[idx]
            try:
                return next(iterator)
            except StopIteration:
                fresh = iter(iterable)
                try:
                    item = next(fresh)
                    pool[idx] = (name, iterable, fresh, weight)
                    return item
                except StopIteration:
                    pool.pop(idx)
        return None

    def __iter__(self) -> Iterator[dict[str, Any]]:
        """Yield records selecting the active macro domain with the largest deficit."""
        if self.total_records == 0:
            return
        rng = random.Random(self.seed)
        pools: dict[
            str, list[tuple[str, Iterable[dict[str, Any]], Iterator[dict[str, Any]], float]]
        ]
        pools = {
            dom: [(n, src, iter(src), w) for n, src, w in entries]
            for dom, entries in self._grouped.items()
        }
        self.domain_counts = dict.fromkeys(self.domain_targets, 0)
        yielded = 0
        while pools and (self.total_records is None or yielded < self.total_records):
            denom = max(1, yielded)
            ordered = sorted(
                (d for d in MACRO_DOMAIN_ORDER if d in pools),
                key=lambda d: self.domain_targets[d] - (self.domain_counts[d] / denom),
                reverse=True,
            )
            emitted = False
            for dom in ordered:
                record = self._draw_from_domain(rng, pools[dom])
                if record is None:
                    pools.pop(dom)
                    continue
                self.domain_counts[dom] += 1
                yielded += 1
                yield record
                emitted = True
                break
            if not emitted:
                break
