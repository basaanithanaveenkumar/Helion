"""Deterministic, seeded weighted interleave sampler with two-stage annealing."""

import random
from collections.abc import Iterable, Iterator
from typing import Any


class MixtureSampler:
    """Interleaves multiple named dataset iterables by weight, switching to anneal stage."""

    def __init__(
        self,
        stable_sources: list[tuple[str, Iterable[dict[str, Any]], float]],
        anneal_sources: list[tuple[str, Iterable[dict[str, Any]], float]] | None = None,
        anneal_start_fraction: float = 0.875,
        total_records: int | None = None,
        seed: int = 42,
    ) -> None:
        """Validate that weights in each non-empty stage sum to 1.0 within 1e-6."""
        self._validate_stage("stable", stable_sources, allow_empty=False)
        self._validate_stage("anneal", anneal_sources or [], allow_empty=True)
        if not 0.0 <= anneal_start_fraction <= 1.0:
            raise ValueError(
                f"anneal_start_fraction must be in [0.0, 1.0], got {anneal_start_fraction}."
            )
        if total_records is not None and total_records < 0:
            raise ValueError(f"total_records must be >= 0, got {total_records}.")
        self.stable_sources = list(stable_sources)
        self.anneal_sources = list(anneal_sources or [])
        self.anneal_start_fraction = anneal_start_fraction
        self.total_records = total_records
        self.seed = seed

    def _validate_stage(
        self,
        stage_name: str,
        sources: list[tuple[str, Iterable[dict[str, Any]], float]],
        allow_empty: bool,
    ) -> None:
        """Ensure stage weights are positive and sum to 1.0 within 1e-6."""
        if not sources:
            if not allow_empty:
                raise ValueError(f"Stage '{stage_name}' must contain at least one dataset source.")
            return
        total = 0.0
        for name, _, weight in sources:
            if weight <= 0.0:
                raise ValueError(
                    f"Weight for '{name}' in '{stage_name}' must be > 0, got {weight}."
                )
            total += weight
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"Weights in stage '{stage_name}' must sum to 1.0 (+/-1e-6), got {total:.8f}."
            )

    def _draw_from_stage(
        self,
        rng: random.Random,
        iters: list[tuple[str, Iterable[dict[str, Any]], Iterator[dict[str, Any]], float]],
    ) -> dict[str, Any] | None:
        """Sample one record from active stage iterators, exhausting gracefully if empty."""
        if not iters:
            return None
        weights = [entry[3] for entry in iters]
        chosen_idx = rng.choices(range(len(iters)), weights=weights, k=1)[0]
        name, iterable, iterator, weight = iters[chosen_idx]
        try:
            return next(iterator)
        except StopIteration:
            fresh = iter(iterable)
            try:
                item = next(fresh)
                iters[chosen_idx] = (name, iterable, fresh, weight)
                return item
            except StopIteration:
                iters.pop(chosen_idx)
                return self._draw_from_stage(rng, iters)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        """Yield records deterministically, switching to ``anneal_sources`` past threshold."""
        rng = random.Random(self.seed)
        stable_iters = [(n, src, iter(src), w) for n, src, w in self.stable_sources]
        anneal_iters = [(n, src, iter(src), w) for n, src, w in self.anneal_sources]
        yielded = 0
        anneal_step = (
            int(self.total_records * self.anneal_start_fraction)
            if self.total_records is not None
            else None
        )
        while self.total_records is None or yielded < self.total_records:
            use_anneal = (
                bool(anneal_iters)
                and anneal_step is not None
                and yielded >= anneal_step
            )
            pool = anneal_iters if use_anneal else stable_iters
            record = self._draw_from_stage(rng, pool)
            if record is None:
                break
            yield record
            yielded += 1
