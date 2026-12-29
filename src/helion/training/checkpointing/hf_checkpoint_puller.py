"""Downloads latest checkpoint, dataloader state, and TensorBoard logs from Hugging Face."""

from pathlib import Path

from loguru import logger

from helion.training.engine.hf_sync_config import HfSyncConfig

_PULL_PATTERNS = ("latest.pt", "dataloader_state.json", "tb/**")


class HfCheckpointPuller:
    """Pulls a run subfolder from a Hugging Face model repo into local ``output_dir``."""

    def __init__(self, output_dir: str | Path, config: HfSyncConfig) -> None:
        """Bind local ``output_dir`` and ``HfSyncConfig``."""
        self.output_dir = Path(output_dir)
        self.config = config
        self.path_in_repo = config.path_in_repo or self.output_dir.name

    def pull_latest(self) -> Path | None:
        """Download ``latest.pt``, ``dataloader_state.json``, and ``tb/**`` if present on HF."""
        if not self.config.repo_id:
            logger.warning("auto_resume_from_hf=true but hf_sync.repo_id is unset; skipping pull.")
            return None
        try:
            from huggingface_hub import HfApi, snapshot_download

            api = HfApi()
            repo_files = set(api.list_repo_files(self.config.repo_id, repo_type="model"))
            prefix = f"{self.path_in_repo}/"
            if not any(f.startswith(prefix) and f.endswith("latest.pt") for f in repo_files):
                logger.info(
                    "No remote checkpoint found at {}/{}latest.pt; starting fresh.",
                    self.config.repo_id,
                    prefix,
                )
                return None

            self.output_dir.mkdir(parents=True, exist_ok=True)
            allow = [f"{prefix}{pat}" for pat in _PULL_PATTERNS]
            snapshot_download(
                repo_id=self.config.repo_id,
                repo_type="model",
                local_dir=str(self.output_dir.parent),
                allow_patterns=allow,
            )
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
