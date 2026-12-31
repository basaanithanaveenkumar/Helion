"""Atomic decoder-block progressive training scheduler (10% active + 10% equally sampled)."""

import random
from typing import Any, Literal

import torch.nn as nn
from loguru import logger

from helion.training.engine.decoder_block_discoverer import DecoderBlockDiscoverer
from helion.training.engine.progressive_layer_config import ProgressiveLayerConfig


class ProgressiveLayerScheduler:
    """Trains contiguous active decoder blocks plus shuffled-bag equally-sampled upper blocks."""

    def __init__(self, model: nn.Module, config: ProgressiveLayerConfig) -> None:
        """Discover atomic decoder blocks, build stage windows, and initialize sampler state."""
        self.model = model
        self.config = config
        self.granularity: Literal["decoder_block", "macro"] = self._resolve_granularity()
        self._embed_params, self._head_params = DecoderBlockDiscoverer.discover_embed_and_head(model)  # noqa: E501
        self._core_indices: set[int] = set()
        self._core_runner_params: list[nn.Parameter] = []
        self.stages = self._init_stages(model)
        if not self.stages:
            raise ValueError("ProgressiveLayerScheduler found no trainable block stages on model.")
        self.active_block_count = self._resolve_active_count(len(self.stages))
        self.stage_windows = self._build_stage_windows(len(self.stages), self.active_block_count)
        self._rng = random.Random(config.seed)
        self.active_idx: int = -1
        self.sampled_upper: list[int] = []
        self._upper_bag: list[int] = []
        self.last_sample_bucket: int = -1

    def _resolve_granularity(self) -> Literal["decoder_block", "macro"]:
        if self.config.granularity == "macro":
            return "macro"
        # Default "auto" (and "layer") always uses atomic decoder blocks for looped & stacked LMs.
        return "decoder_block"

    def _init_stages(self, model: nn.Module) -> list[tuple[str, list[nn.Parameter]]]:
        if self.granularity == "macro":
            stages = DecoderBlockDiscoverer.discover_macro_stages(model)
            if stages:
                return stages
        blocks, core_idx, runner_p = DecoderBlockDiscoverer.discover_decoder_blocks(model)
        self._core_indices = core_idx
        self._core_runner_params = runner_p
        return blocks

    def _resolve_active_count(self, total_blocks: int) -> int:
        if self.config.active_blocks is not None:
            return min(total_blocks, self.config.active_blocks)
        return min(total_blocks, max(1, round(total_blocks * self.config.active_block_fraction)))

    @staticmethod
    def _build_stage_windows(total_blocks: int, active_count: int) -> list[tuple[int, int]]:
        return [(i, min(i + active_count, total_blocks)) for i in range(0, total_blocks, active_count)]  # noqa: E501

    def _upper_sample_count(self, upper_len: int) -> int:
        if upper_len <= 0:
            return 0
        if self.config.sampled_upper_blocks is not None:
            return min(upper_len, self.config.sampled_upper_blocks)
        if self.config.upper_sample_fraction == 0.0 and self.config.min_upper_sampled == 0:
            return 0
        raw_k = round(len(self.stages) * self.config.upper_sample_fraction)
        return min(upper_len, max(self.config.min_upper_sampled, raw_k))

    @staticmethod
    def _set_requires_grad(param: nn.Parameter, enabled: bool) -> None:
        if not enabled:
            param.grad = None
        param.requires_grad = enabled

    def _apply_embed_head_policy(self) -> None:
        shared = {id(p) for p in self._embed_params} & {id(p) for p in self._head_params}
        tie_on = not (self.config.freeze_embeddings and self.config.freeze_head)
        for params, freeze in (
            (self._embed_params, self.config.freeze_embeddings),
            (self._head_params, self.config.freeze_head),
        ):
            for param in params:
                self._set_requires_grad(param, tie_on if id(param) in shared else not freeze)

    def _draw_equal_upper(self, upper: list[int], count: int) -> list[int]:
        """Draw ``count`` distinct upper indices using a persistent shuffled round-robin bag."""
        if not upper or count <= 0:
            return []
        count = min(count, len(upper))
        upper_set = set(upper)
        self._upper_bag = [idx for idx in self._upper_bag if idx in upper_set]
        chosen: list[int] = []
        chosen_set: set[int] = set()
        deferred: list[int] = []
        while len(chosen) < count:
            if not self._upper_bag:
                refill = list(upper)
                self._rng.shuffle(refill)
                self._upper_bag.extend(refill)
            idx = self._upper_bag.pop()
            if idx in chosen_set:
                deferred.append(idx)
            else:
                chosen.append(idx)
                chosen_set.add(idx)
        if deferred:
            # Return deferred items so every upper block keeps exact cycle multiplicity.
            self._upper_bag.extend(deferred)
        return sorted(chosen)

    def apply(self, step: int) -> dict[str, Any]:
        """Update ``requires_grad`` for 1-based ``step`` and return active/sampled block status."""
        if step < 1:
            raise ValueError(f"step must be >= 1, got {step}.")
        stage_idx = min((step - 1) // self.config.steps_per_stage, len(self.stage_windows) - 1)
        start, end = self.stage_windows[stage_idx]
        bucket = (step - 1) // self.config.sample_interval_steps
        stage_changed = stage_idx != self.active_idx
        if stage_changed:
            self._upper_bag = []
        if stage_changed or bucket != self.last_sample_bucket:
            self.active_idx = stage_idx
            self.last_sample_bucket = bucket
            upper = list(range(end, len(self.stages)))
            self.sampled_upper = self._draw_equal_upper(upper, self._upper_sample_count(len(upper)))
        active_set, sampled_set = set(range(start, end)), set(self.sampled_upper)
        trainable_set = active_set | sampled_set
        self._apply_embed_head_policy()
        for idx, (_, params) in enumerate(self.stages):
            for param in params:
                self._set_requires_grad(param, idx in trainable_set)
        core_active = bool(trainable_set & self._core_indices)
        for param in self._core_runner_params:
            self._set_requires_grad(param, core_active)
        active_names = [self.stages[i][0] for i in range(start, end)]
        sampled_names = [self.stages[i][0] for i in self.sampled_upper]
        frozen_names = [self.stages[i][0] for i in range(start)]
        if stage_changed:
            logger.info(
                "Progressive stage {} / {} at step {}: active={} frozen={} sampled_upper={}",
                stage_idx + 1, len(self.stage_windows), step,
                active_names, len(frozen_names), sampled_names,
            )
        return {
            "active_idx": stage_idx, "active_stage": active_names[0],
            "active_blocks": active_names, "frozen_stages": frozen_names,
            "sampled_upper_stages": sampled_names, "trainable_block_count": len(trainable_set),
        }

    def state_dict(self) -> dict[str, Any]:
        """Return serializable scheduler state including shuffled bag and RNG state."""
        return {
            "active_idx": self.active_idx,
            "sampled_upper": list(self.sampled_upper),
            "upper_bag": list(self._upper_bag),
            "last_sample_bucket": self.last_sample_bucket,
            "rng": self._rng.getstate(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore scheduler state from a checkpoint dict."""
        self.active_idx = int(state.get("active_idx", -1))
        self.sampled_upper = [int(i) for i in state.get("sampled_upper", [])]
        self._upper_bag = [int(i) for i in state.get("upper_bag", [])]
        self.last_sample_bucket = int(state.get("last_sample_bucket", -1))
        if "rng" in state:
            self._rng.setstate(state["rng"])
