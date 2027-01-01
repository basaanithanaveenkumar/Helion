"""Background HF run uploader isolating network/hashing in a CPU-only OS subprocess."""

from __future__ import annotations

import multiprocessing as mp
import os
import threading
from collections.abc import Callable
from multiprocessing.process import BaseProcess
from pathlib import Path

from loguru import logger

from helion.training.engine.hf_sync_config import HfSyncConfig

UploadFn = Callable[[Path, str, str, bool], None]
WorkerFn = Callable[[str, str, str, bool, list[str]], None]


def _hf_upload_worker(
    folder_str: str, repo_id: str, path_in_repo: str, private: bool, allow_patterns: list[str]
) -> None:
    """Subprocess entry point running HF upload strictly on CPU without touching CUDA."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    HfRunSyncer._default_upload(Path(folder_str), repo_id, path_in_repo, private, allow_patterns)


class HfRunSyncer:
    """Uploads ``output_dir`` to Hugging Face in a separate OS process without stalling the GPU."""

    def __init__(
        self, output_dir: str | Path, config: HfSyncConfig,
        upload_fn: UploadFn | None = None, use_subprocess: bool = True,
        worker_fn: WorkerFn | None = None,
    ) -> None:
        """Validate config and prepare scheduler thread and subprocess controls."""
        self.output_dir = Path(output_dir)
        self.config = config
        self.interval_seconds = float(config.interval_hours) * 3600.0
        self.path_in_repo = config.path_in_repo or self.output_dir.name
        self._upload_fn, self.use_subprocess = upload_fn, use_subprocess
        self._worker_fn: WorkerFn = worker_fn or _hf_upload_worker
        self._upload_lock, self._proc_lock = threading.Lock(), threading.Lock()
        self._stop_event, self._stopping = threading.Event(), False
        self._thread: threading.Thread | None = None
        self._aux_threads: list[threading.Thread] = []
        self._active_proc: BaseProcess | None = None

    @staticmethod
    def _default_upload(
        folder: Path, repo_id: str, path_in_repo: str, private: bool, allow_patterns: list[str]
    ) -> None:
        """Upload only ``allow_patterns`` via ``HfApi``, skipping ``*.tmp`` and ``step_*.pt``."""
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
        api.upload_folder(
            folder_path=str(folder), repo_id=repo_id, path_in_repo=path_in_repo,
            repo_type="model", allow_patterns=allow_patterns,
            ignore_patterns=["*.tmp", "step_*.pt"],
            commit_message=f"Sync {path_in_repo} (latest/best checkpoints, configs + TB logs)",
        )

    def _run_upload_subprocess(self, repo_id: str, patterns: list[str]) -> None:
        """Spawn a CPU-only OS process so hashing/network I/O never holds the training GIL."""
        ctx = mp.get_context("spawn")
        args = (str(self.output_dir), repo_id, self.path_in_repo, self.config.private, list(patterns))  # noqa: E501
        proc = ctx.Process(target=self._worker_fn, args=args, name="helion-hf-upload", daemon=True)
        with self._proc_lock:
            if self._stopping:
                return
            prev_cuda = os.environ.get("CUDA_VISIBLE_DEVICES")
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
            try:
                proc.start()
            finally:
                if prev_cuda is None:
                    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
                else:
                    os.environ["CUDA_VISIBLE_DEVICES"] = prev_cuda
            self._active_proc = proc
        try:
            proc.join()
        finally:
            with self._proc_lock:
                if self._active_proc is proc:
                    self._active_proc = None
        with self._proc_lock:
            stopping = self._stopping
        if proc.exitcode != 0 and not stopping:
            raise RuntimeError(f"HF upload subprocess exited with code {proc.exitcode}.")

    def _terminate_active_proc(self, timeout: float) -> None:
        """Mark stopping and terminate/kill any active upload subprocess."""
        with self._proc_lock:
            self._stopping = True
            proc = self._active_proc
        if proc is not None and proc.is_alive():
            proc.terminate()
            proc.join(timeout=min(2.0, timeout))
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=1.0)

    def _should_use_subprocess(self) -> bool:
        """Skip subprocess spawn only when tests monkeypatch ``_default_upload`` directly."""
        return self.use_subprocess and (
            self._worker_fn is not _hf_upload_worker
            or type(self)._default_upload is _ORIG_DEFAULT_UPLOAD
        )

    def _push_patterns(self, patterns: list[str]) -> bool:
        """Upload files matching ``patterns`` from ``output_dir``; return True on success."""
        if not self.config.enabled or not self.config.repo_id or not self.output_dir.is_dir():
            return False
        repo_id = self.config.repo_id
        try:
            with self._upload_lock:
                if self._upload_fn is not None:
                    self._upload_fn(
                        self.output_dir, repo_id, self.path_in_repo, self.config.private
                    )
                elif self._should_use_subprocess():
                    self._run_upload_subprocess(repo_id, patterns)
                else:
                    self._default_upload(
                        self.output_dir, repo_id, self.path_in_repo, self.config.private, patterns
                    )
            logger.info("HF sync uploaded {} -> {} ({})", self.output_dir, repo_id, self.path_in_repo)  # noqa: E501
            return True
        except Exception as exc:
            logger.warning("HF sync failed for {}: {}", self.output_dir, exc)
            return False

    def _spawn_aux(self, name: str, fn: Callable[..., object], args: tuple[object, ...] = ()) -> None:  # noqa: E501
        self._aux_threads = [t for t in self._aux_threads if t.is_alive()]
        thr = threading.Thread(target=fn, args=args, name=name, daemon=True)
        self._aux_threads.append(thr)
        thr.start()

    def push_once(self) -> bool:
        """Attempt one upload of ``output_dir``; return True on success, False otherwise."""
        return self._push_patterns(self.config.allow_patterns)

    def push_configs_async(self) -> bool:
        """Spawn a non-blocking upload for ``*.yaml`` config snapshots in ``output_dir``."""
        if not self.config.enabled or not self.config.repo_id or not self.output_dir.is_dir():
            return False
        yaml_patterns = [p for p in self.config.allow_patterns if p.endswith(".yaml")]
        if not yaml_patterns:
            return False
        self._spawn_aux("helion-hf-sync-configs", self._push_patterns, (yaml_patterns,))
        return True

    def _run_loop(self) -> None:
        while not self._stop_event.wait(self.interval_seconds):
            self.push_once()

    def start(self) -> bool:
        """Start the background scheduler thread when enabled with a ``repo_id``."""
        if not self.config.enabled or not self.config.repo_id:
            if self.config.enabled and not self.config.repo_id:
                logger.warning("hf_sync.enabled=true but hf_sync.repo_id is unset; skipping sync.")
            return False
        if self._thread is not None and self._thread.is_alive():
            return True
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, name="helion-hf-sync", daemon=True)
        self._thread.start()
        return True

    def trigger_push(self) -> bool:
        """Spawn a non-blocking one-shot upload (e.g. when a new best checkpoint saves)."""
        if not self.config.enabled or not self.config.repo_id:
            return False
        self._spawn_aux("helion-hf-sync-best", self.push_once)
        return True

    def stop(self, final_push: bool = True, join_timeout: float = 5.0) -> None:
        """Terminate any active subprocess first, join threads, and optionally run final push."""
        self._stop_event.set()
        self._terminate_active_proc(join_timeout)
        if self._thread is not None:
            self._thread.join(timeout=join_timeout)
            self._thread = None
        for thr in list(self._aux_threads):
            thr.join(timeout=join_timeout)
        self._aux_threads.clear()
        with self._proc_lock:
            self._stopping = False
        if final_push and self.config.enabled and self.config.repo_id:
            self.push_once()


_ORIG_DEFAULT_UPLOAD = HfRunSyncer._default_upload
