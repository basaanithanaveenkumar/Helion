"""Fresh-pod Stage 1 -> Stage 2 checkpoint seeding and dataloader restoration helpers."""

import math
import pickle
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from loguru import logger

from helion.data.datasets.rolling_token_dataset import RollingTokenDataset
from helion.data.packing.rolling_manifest import RollingManifest
from helion.training.checkpointing.dataloader_state_store import DataloaderStateStore
from helion.training.engine.hf_sync_config import HfSyncConfig

_INIT_DIRNAME = "_init_source"
_INIT_PULL_PATTERNS = ("latest.pt", "dataloader_state.json")


class StageInitLoader:
    """Pulls Stage 1 HF weights/loader state into ``_init_source/`` and restores cleanly."""

    @staticmethod
    def pull_hf_init(
        output_dir: str | Path, hf_sync: HfSyncConfig, source_path_in_repo: str
    ) -> Path | None:
        """Download only ``latest.pt`` and ``dataloader_state.json`` into ``_init_source/``."""
        source_path = source_path_in_repo.strip("/")
        if not hf_sync.repo_id:
            logger.warning(
                "init_from_hf_path='{}' set but hf_sync.repo_id is unset; skipping pull.",
                source_path,
            )
            return None
        if not source_path:
            logger.warning("init_from_hf_path is empty; skipping HF init pull.")
            return None
        init_dir = Path(output_dir) / _INIT_DIRNAME
        existing_ckpt = init_dir / "latest.pt"
        if existing_ckpt.is_file():
            logger.info(
                "Reusing already-downloaded Stage 1 init checkpoint at '{}'.", existing_ckpt
            )
            return existing_ckpt
        try:
            from huggingface_hub import HfApi, snapshot_download

            api = HfApi()
            prefix = f"{source_path}/"
            remote_ckpt = f"{prefix}latest.pt"
            logger.info(
                "Checking Stage 1 init checkpoint at {}/{}...", hf_sync.repo_id, remote_ckpt
            )
            exists = (
                api.file_exists(hf_sync.repo_id, remote_ckpt, repo_type="model")
                if hasattr(api, "file_exists")
                else any(
                    f.startswith(prefix) and f.endswith("latest.pt")
                    for f in api.list_repo_files(hf_sync.repo_id, repo_type="model")
                )
            )
            if not exists:
                logger.warning("No remote seed checkpoint found at {}/{}.", hf_sync.repo_id, remote_ckpt)  # noqa: E501
                return None

            init_dir.mkdir(parents=True, exist_ok=True)
            allow = [f"{prefix}{pat}" for pat in _INIT_PULL_PATTERNS]
            logger.info(
                "Downloading Stage 1 init checkpoint from {}/{} "
                "(latest.pt, dataloader_state.json) into {}...",
                hf_sync.repo_id, source_path, init_dir,
            )
            snapshot_download(
                repo_id=hf_sync.repo_id, repo_type="model",
                local_dir=str(init_dir), allow_patterns=allow,
            )
            nested_dir = init_dir / source_path
            if nested_dir.is_dir():
                for name in _INIT_PULL_PATTERNS:
                    if (src := nested_dir / name).is_file():
                        shutil.move(str(src), str(init_dir / name))
            ckpt_path = init_dir / "latest.pt"
            if ckpt_path.is_file():
                logger.info(
                    "Pulled Stage 1 init checkpoint from {}/{} -> {}",
                    hf_sync.repo_id, source_path, ckpt_path,
                )
                return ckpt_path
        except Exception as exc:
            logger.warning("HF init pull failed for {}/{}: {}.", hf_sync.repo_id, source_path, exc)
        return None

    @staticmethod
    def load_loader_state(init_path: str | Path) -> dict[str, Any] | None:
        """Load loader state from sibling ``dataloader_state.json`` or embedded checkpoint."""
        ckpt_path = Path(init_path)
        store = DataloaderStateStore(ckpt_path.parent)
        sidecar = store.load()
        if sidecar is not None:
            if "loader_state" not in sidecar and "loader_step" not in sidecar and "step" in sidecar:
                return dict(sidecar)
            return store.to_loader_state(sidecar)
        if not ckpt_path.is_file():
            return None
        try:
            try:
                payload = torch.load(ckpt_path, map_location="cpu", weights_only=True, mmap=True)
            except (pickle.UnpicklingError, RuntimeError, TypeError):
                payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        except Exception as exc:
            logger.warning("Failed to read embedded loader state from '{}': {}", ckpt_path, exc)
            return None
        loader_state = payload.get("loader") if isinstance(payload, dict) else None
        return dict(loader_state) if isinstance(loader_state, dict) else None

    @staticmethod
    def _rebase_overbuffered_state(
        wrapped: dict[str, Any], loader_state: Mapping[str, Any],
        seq_len: int, batch_size: int | None,
    ) -> dict[str, Any]:
        """Scale down producer lookahead when it raced >2x past GPU-consumed tokens."""
        if batch_size is None or batch_size < 1 or wrapped.get("consumer_accurate"):
            return wrapped
        loader_step = int(loader_state.get("step", 0))
        il = wrapped.get("interleave_state.json")
        if wrapped.get("phase1_done") or loader_step <= 0 or not isinstance(il, dict):
            return wrapped
        consumed_tokens = loader_step * batch_size * (seq_len + 1)
        emitted_total = int(il.get("emitted_total", 0))
        if emitted_total <= int(consumed_tokens * 2.0):
            return wrapped
        target_tokens = min(emitted_total, math.ceil(consumed_tokens * 1.25))
        scale = target_tokens / float(emitted_total)
        new_il = dict(il)
        new_il["emitted_total"] = target_tokens
        if isinstance(il.get("emitted_by_source"), dict):
            new_il["emitted_by_source"] = {
                k: int(round(int(v) * scale)) for k, v in il["emitted_by_source"].items()
            }
        if isinstance(il.get("repeats_by_source"), dict):
            new_il["repeats_by_source"] = {k: 0 for k in il["repeats_by_source"]}
        if isinstance(il.get("raw_rows_by_source"), dict):
            new_il["raw_rows_by_source"] = {
                k: math.ceil(int(v) * scale) for k, v in il["raw_rows_by_source"].items()
            }
        old_docs, new_docs = 0, 0
        if isinstance(docs := il.get("docs_consumed_by_source"), dict):
            old_docs = sum(int(v) for v in docs.values())
            scaled_docs = {k: math.ceil(int(v) * scale) for k, v in docs.items()}
            new_docs = sum(scaled_docs.values())
            new_il["docs_consumed_by_source"] = scaled_docs
        logger.info(
            "Scaled over-buffered interleave_state from {:,} -> {:,} tokens "
            "({:,} -> {:,} docs; consumed={:,} tokens).",
            emitted_total, target_tokens, old_docs, new_docs, consumed_tokens,
        )
        return {**wrapped, "interleave_state.json": new_il}

    @staticmethod
    def seed_rolling_cache(
        init_path: str | Path, cache_dir: str | Path, seq_len: int, batch_size: int | None = None
    ) -> bool:
        """Seed ``interleave_state.json`` before spawning producer if manifest has no entries."""
        if RollingManifest(cache_dir).load_entries():
            return False
        loader_state = StageInitLoader.load_loader_state(init_path)
        if not isinstance(loader_state, dict):
            return False
        producer_state = loader_state.get("producer_state")
        if not isinstance(producer_state, dict) or not producer_state:
            return False
        known_keys = {"interleave_state.json", "interleave_state_cooldown.json", "phase1_done"}
        wrapped = (
            producer_state
            if any(k in producer_state for k in known_keys)
            else {"interleave_state.json": producer_state}
        )
        wrapped = StageInitLoader._rebase_overbuffered_state(wrapped, loader_state, seq_len, batch_size)  # noqa: E501
        RollingTokenDataset(cache_dir=cache_dir, seq_len=seq_len + 1).restore_producer_state(wrapped)  # noqa: E501
        logger.info("Seeded rolling cache '{}' with checkpoint producer_state from '{}'.", cache_dir, init_path)  # noqa: E501
        return True

    @staticmethod
    def restore_loader(
        train_loader: Any, init_path: str | Path, rebased_fresh_cache: bool = False
    ) -> bool:
        """Restore Stage 1 loader state; reset ``step=0`` when freshly seeded on empty cache."""
        loader_state = StageInitLoader.load_loader_state(init_path)
        if loader_state is None:
            return False
        state = dict(loader_state)
        if rebased_fresh_cache:
            state["step"] = 0
            logger.info("Rebased Stage 1 loader cursor to step=0 for freshly seeded rolling cache.")
        train_loader.load_state_dict(state)
        return True
