"""Partial checkpoint loader for weight-only initialization across schema changes."""

from collections.abc import Mapping
from pathlib import Path

import torch
import torch.nn as nn
from loguru import logger
from torch import Tensor


class PartialCheckpointLoader:
    """Loads matching-name, matching-shape weights and reports unmatched keys."""

    @staticmethod
    def load_matching(
        model: nn.Module, state_dict: Mapping[str, Tensor]
    ) -> dict[str, list[str]]:
        """Copy compatible tensors from ``state_dict`` into ``model`` and return a key report."""
        model_state = model.state_dict()
        matched: dict[str, Tensor] = {}
        missing: list[str] = []
        shape_mismatch: list[str] = []

        for key, target in model_state.items():
            if key not in state_dict:
                missing.append(key)
                continue
            src = state_dict[key]
            if tuple(src.shape) != tuple(target.shape):
                shape_mismatch.append(key)
                continue
            matched[key] = src

        unexpected = sorted(k for k in state_dict if k not in model_state)
        missing.sort()
        shape_mismatch.sort()

        if matched:
            model.load_state_dict(matched, strict=False)

        logger.info(
            "Partial checkpoint load: matched={}, missing={}, shape_mismatch={}, unexpected={}",
            len(matched),
            len(missing),
            len(shape_mismatch),
            len(unexpected),
        )
        if missing:
            logger.info("Missing keys (initialized fresh, up to 10): {}", missing[:10])
        if shape_mismatch:
            logger.warning("Shape-mismatched keys (up to 10): {}", shape_mismatch[:10])
        if unexpected:
            logger.warning("Unexpected checkpoint keys (ignored, up to 10): {}", unexpected[:10])

        return {
            "matched": sorted(matched.keys()),
            "missing": missing,
            "shape_mismatch": shape_mismatch,
            "unexpected": unexpected,
        }

    @classmethod
    def load_from_file(
        cls, model: nn.Module, path: str | Path, map_location: str = "cpu"
    ) -> dict[str, list[str]]:
        """Load a checkpoint file (raw state dict or ``{"model": ...}``) partially into model."""
        ckpt_path = Path(path)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"init_from checkpoint not found: {ckpt_path}")
        if map_location == "cpu":
            try:
                payload = torch.load(ckpt_path, map_location="cpu", weights_only=True, mmap=True)
            except (TypeError, RuntimeError):
                payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        else:
            payload = torch.load(ckpt_path, map_location=map_location, weights_only=True)
        if not isinstance(payload, Mapping):
            raise ValueError(f"Unsupported checkpoint payload type in {ckpt_path}: {type(payload)}")
        state_dict = payload["model"] if "model" in payload else payload
        if not isinstance(state_dict, Mapping):
            raise ValueError(f"Checkpoint 'model' entry in {ckpt_path} is not a state dict.")
        return cls.load_matching(model, state_dict)

    @staticmethod
    def unmatched_parameter_names(
        model: nn.Module, report: Mapping[str, list[str]]
    ) -> list[str]:
        """Return trainable parameter names on ``model`` that were missing or shape-mismatched."""
        unmatched = set(report.get("missing", ())) | set(report.get("shape_mismatch", ()))
        return [name for name, _ in model.named_parameters() if name in unmatched]
