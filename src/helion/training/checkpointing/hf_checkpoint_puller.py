"""Downloads latest checkpoint, dataloader state, and TensorBoard logs from Hugging Face."""

import shutil
from pathlib import Path
from typing import Any

from loguru import logger

from helion.training.engine.hf_sync_config import HfSyncConfig

_PULL_PATTERNS = ("latest.pt", "dataloader_state.json", "tb/**")
_STAGE_DIRNAME = ".hf_pull_tmp"


class HfCheckpointPuller:
    """Pulls a run subfolder from a Hugging Face model repo into local ``output_dir``."""

    def __init__(self, output_dir: str | Path, config: HfSyncConfig) -> None:
        """Bind local ``output_dir`` and ``HfSyncConfig``."""
        self.output_dir = Path(output_dir)
        self.config = config
        self.path_in_repo = (config.path_in_repo or "").strip("/") or self.output_dir.name

    def _download_into_output_dir(self, snapshot_download: Any, allow: list[str]) -> None:
        """Download matching HF files into ``output_dir``, staging if repo path differs."""
        if self.path_in_repo == self.output_dir.name:
            snapshot_download(
                repo_id=self.config.repo_id,
                repo_type="model",
                local_dir=str(self.output_dir.parent),
                allow_patterns=allow,
            )
            return
        staging_dir = self.output_dir / _STAGE_DIRNAME
        staging_dir.mkdir(parents=True, exist_ok=True)
        try:
            snapshot_download(
                repo_id=self.config.repo_id,
                repo_type="model",
                local_dir=str(staging_dir),
                allow_patterns=allow,
            )
            nested_dir = staging_dir / self.path_in_repo
            if not nested_dir.is_dir():
                return
            for name in ("latest.pt", "dataloader_state.json"):
                src = nested_dir / name
                if src.is_file():
                    shutil.move(str(src), str(self.output_dir / name))
            src_tb = nested_dir / "tb"
            if src_tb.is_dir():
                dst_tb = self.output_dir / "tb"
                if dst_tb.exists():
                    shutil.copytree(src_tb, dst_tb, dirs_exist_ok=True)
                else:
                    shutil.move(str(src_tb), str(dst_tb))
        finally:
            shutil.rmtree(staging_dir, ignore_errors=True)

    def pull_latest(self) -> Path | None:
        """Download ``latest.pt``, ``dataloader_state.json``, and ``tb/**`` if present on HF."""
        if not self.config.repo_id:
            logger.warning("auto_resume_from_hf=true but hf_sync.repo_id is unset; skipping pull.")
            return None
        try:
            from huggingface_hub import HfApi, snapshot_download

            api = HfApi()
            prefix = f"{self.path_in_repo}/"
            remote_ckpt = f"{prefix}latest.pt"
            exists = (
                api.file_exists(self.config.repo_id, remote_ckpt, repo_type="model")
                if hasattr(api, "file_exists")
                else any(
                    f.startswith(prefix) and f.endswith("latest.pt")
                    for f in api.list_repo_files(self.config.repo_id, repo_type="model")
                )
            )
            if not exists:
                logger.info(
                    "No remote checkpoint found at {}/{} (no existing run checkpoint to resume).",
                    self.config.repo_id,
                    remote_ckpt,
                )
                return None

            self.output_dir.mkdir(parents=True, exist_ok=True)
            allow = [f"{prefix}{pat}" for pat in _PULL_PATTERNS]
            self._download_into_output_dir(snapshot_download, allow)
            ckpt_path = self.output_dir / "latest.pt"
            if ckpt_path.is_file():
                logger.info(
                    "Pulled latest checkpoint from {}/{} -> {}",
                    self.config.repo_id,
                    self.path_in_repo,
                    ckpt_path,
                )
                return ckpt_path
        except Exception as exc:
            logger.warning(
                "HF checkpoint pull failed for {}/{}: {} (continuing without HF resume).",
                self.config.repo_id,
                self.path_in_repo,
                exc,
            )
        return None
