"""Background daemon thread that periodically uploads an experiment run folder to HF."""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path

from loguru import logger

from helion.training.engine.hf_sync_config import HfSyncConfig

UploadFn = Callable[[Path, str, str, bool], None]


class HfRunSyncer:
    """Uploads ``output_dir`` to Hugging Face every ``interval_hours`` without blocking training."""

    def __init__(
        self,
        output_dir: str | Path,
        config: HfSyncConfig,
        upload_fn: UploadFn | None = None,
    ) -> None:
        """Validate config and prepare daemon thread controls (not started automatically)."""
        self.output_dir = Path(output_dir)
        self.config = config
        self.interval_seconds = float(config.interval_hours) * 3600.0
        self.path_in_repo = config.path_in_repo or self.output_dir.name
        self._upload_fn = upload_fn
        self._upload_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._config_thread: threading.Thread | None = None

    @staticmethod
    def _default_upload(
        folder: Path,
        repo_id: str,
        path_in_repo: str,
        private: bool,
        allow_patterns: list[str],
    ) -> None:
        """Upload only ``allow_patterns`` via ``HfApi``, skipping ``*.tmp`` and ``step_*.pt``."""
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
        api.upload_folder(
            folder_path=str(folder),
            repo_id=repo_id,
            path_in_repo=path_in_repo,
            repo_type="model",
            allow_patterns=allow_patterns,
            ignore_patterns=["*.tmp", "step_*.pt"],
            commit_message=(
                f"Sync {path_in_repo} (latest/best checkpoints, configs + TensorBoard logs)"
            ),
        )

    def _push_patterns(self, patterns: list[str]) -> bool:
        """Upload files matching ``patterns`` from ``output_dir``; return True on success."""
        if not self.config.enabled or not self.config.repo_id:
            return False
        if not self.output_dir.is_dir():
            return False
        try:
            with self._upload_lock:
                if self._upload_fn is None:
                    self._default_upload(
                        self.output_dir,
                        self.config.repo_id,
                        self.path_in_repo,
                        self.config.private,
                        patterns,
                    )
                else:
                    self._upload_fn(
                        self.output_dir, self.config.repo_id, self.path_in_repo, self.config.private
                    )
            logger.info(
                "HF sync uploaded {} -> {} ({})",
                self.output_dir,
                self.config.repo_id,
                self.path_in_repo,
            )
            return True
        except Exception as exc:
            logger.warning("HF sync failed for {}: {}", self.output_dir, exc)
            return False

    def push_once(self) -> bool:
        """Attempt one upload of ``output_dir``; return True on success, False otherwise."""
        return self._push_patterns(self.config.allow_patterns)

    def push_configs_async(self) -> bool:
        """Spawn a non-blocking daemon upload for ``*.yaml`` config snapshots in ``output_dir``."""
        if not self.config.enabled or not self.config.repo_id or not self.output_dir.is_dir():
            return False
        yaml_patterns = [p for p in self.config.allow_patterns if p.endswith(".yaml")]
        if not yaml_patterns:
            return False
        self._config_thread = threading.Thread(
            target=self._push_patterns,
            args=(yaml_patterns,),
            name="helion-hf-sync-configs",
            daemon=True,
        )
        self._config_thread.start()
        return True

    def _run_loop(self) -> None:
        """Sleep ``interval_seconds`` between uploads so training never pushes actively."""
        while not self._stop_event.wait(self.interval_seconds):
            self.push_once()

    def start(self) -> bool:
        """Start the background daemon sync thread when enabled with a ``repo_id``."""
        if not self.config.enabled or not self.config.repo_id:
            if self.config.enabled and not self.config.repo_id:
                logger.warning("hf_sync.enabled=true but hf_sync.repo_id is unset; skipping sync.")
            return False
        if self._thread is not None and self._thread.is_alive():
            return True
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop, name="helion-hf-sync", daemon=True
        )
        self._thread.start()
        logger.info(
            "HF background sync started for {} -> {} every {}h",
            self.output_dir,
            self.config.repo_id,
            self.config.interval_hours,
        )
        return True

    def trigger_push(self) -> bool:
        """Spawn a non-blocking one-shot daemon upload (e.g. when a new best checkpoint saves)."""
        if not self.config.enabled or not self.config.repo_id:
            return False
        threading.Thread(target=self.push_once, name="helion-hf-sync-best", daemon=True).start()
        return True

    def stop(self, final_push: bool = True, join_timeout: float = 5.0) -> None:
        """Stop the background thread and optionally perform one final upload."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=join_timeout)
            self._thread = None
        if self._config_thread is not None:
            self._config_thread.join(timeout=join_timeout)
            self._config_thread = None
        if final_push and self.config.enabled and self.config.repo_id:
            self.push_once()
