"""Unit tests for ``HfRunSyncer``."""

import json
import os
import time
from pathlib import Path

import pytest

from helion.training.engine.hf_run_syncer import HfRunSyncer
from helion.training.engine.hf_sync_config import HfSyncConfig


def test_disabled_or_missing_repo_never_starts_or_uploads(tmp_path: Path) -> None:
    calls: list[tuple[Path, str, str, bool]] = []

    def fake_upload(folder: Path, repo_id: str, path_in_repo: str, private: bool) -> None:
        calls.append((folder, repo_id, path_in_repo, private))

    sync_off = HfRunSyncer(tmp_path, HfSyncConfig(enabled=False, repo_id="u/r"), fake_upload)
    assert not sync_off.start()
    assert not sync_off.push_once()
    sync_off.stop(final_push=True)
    assert calls == []

    sync_no_repo = HfRunSyncer(tmp_path, HfSyncConfig(enabled=True, repo_id=None), fake_upload)
    assert not sync_no_repo.start()
    assert calls == []


def test_periodic_upload_waits_for_interval_and_handles_errors(tmp_path: Path) -> None:
    calls: list[tuple[Path, str, str, bool]] = []

    def fake_upload(folder: Path, repo_id: str, path_in_repo: str, private: bool) -> None:
        calls.append((folder, repo_id, path_in_repo, private))
        if len(calls) == 1:
            raise RuntimeError("transient network error")

    cfg = HfSyncConfig(enabled=True, repo_id="org/helion", interval_hours=0.05 / 3600.0)
    syncer = HfRunSyncer(tmp_path, cfg, fake_upload)
    assert syncer.start()
    time.sleep(0.15)
    syncer.stop(final_push=True)
    # First call raised and was swallowed; subsequent calls succeeded cleanly.
    assert len(calls) >= 2
    assert calls[0][1] == "org/helion"
    assert calls[0][2] == tmp_path.name
    assert calls[0][3] is False


def test_trigger_push_runs_non_blocking_upload(tmp_path: Path) -> None:
    calls: list[str] = []
    cfg = HfSyncConfig(enabled=True, repo_id="org/helion", push_on_best=True)
    syncer = HfRunSyncer(tmp_path, cfg, lambda _f, r, _p, _priv: calls.append(r))
    assert syncer.trigger_push()
    deadline = time.time() + 2.0
    while not calls and time.time() < deadline:
        time.sleep(0.01)
    assert calls == ["org/helion"]


def test_push_configs_async_uploads_only_yaml_patterns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``push_configs_async`` passes only ``*.yaml`` patterns to ``_default_upload``."""
    calls: list[tuple[Path, str, str, bool, list[str]]] = []

    def fake_default_upload(
        folder: Path,
        repo_id: str,
        path_in_repo: str,
        private: bool,
        allow_patterns: list[str],
    ) -> None:
        calls.append((folder, repo_id, path_in_repo, private, allow_patterns))

    monkeypatch.setattr(HfRunSyncer, "_default_upload", staticmethod(fake_default_upload))
    cfg = HfSyncConfig(
        enabled=True,
        repo_id="org/helion",
        allow_patterns=["latest.pt", "*.yaml", "tb/**"],
    )
    syncer = HfRunSyncer(tmp_path, cfg)
    assert syncer.push_configs_async() is True

    deadline = time.time() + 2.0
    while not calls and time.time() < deadline:
        time.sleep(0.01)

    assert len(calls) == 1
    assert calls[0] == (tmp_path, "org/helion", tmp_path.name, False, ["*.yaml"])


def test_push_configs_async_returns_false_when_ineligible(tmp_path: Path) -> None:
    """``push_configs_async`` returns False when disabled, missing repo/dir, or no YAML pattern."""
    assert not HfRunSyncer(
        tmp_path, HfSyncConfig(enabled=False, repo_id="org/helion")
    ).push_configs_async()
    assert not HfRunSyncer(
        tmp_path, HfSyncConfig(enabled=True, repo_id=None)
    ).push_configs_async()
    assert not HfRunSyncer(
        tmp_path / "missing_dir", HfSyncConfig(enabled=True, repo_id="org/helion")
    ).push_configs_async()
    assert not HfRunSyncer(
        tmp_path,
        HfSyncConfig(enabled=True, repo_id="org/helion", allow_patterns=["latest.pt", "tb/**"]),
    ).push_configs_async()


def _test_worker(
    folder_str: str,
    repo_id: str,
    path_in_repo: str,
    private: bool,
    allow_patterns: list[str],
) -> None:
    """Picklable subprocess worker recording PID, CUDA env, and allow_patterns."""
    payload = {
        "pid": os.getpid(),
        "cuda": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "patterns": allow_patterns,
    }
    (Path(folder_str) / "worker_result.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )


def _failing_worker(
    folder_str: str,
    repo_id: str,
    path_in_repo: str,
    private: bool,
    allow_patterns: list[str],
) -> None:
    """Picklable subprocess worker that exits with a non-zero status code."""
    raise SystemExit(1)


def test_push_once_spawns_separate_cpu_subprocess(tmp_path: Path) -> None:
    """``push_once`` spawns a separate OS process with CUDA disabled and passes allow_patterns."""
    cfg = HfSyncConfig(
        enabled=True,
        repo_id="org/helion",
        allow_patterns=["latest.pt", "*.yaml"],
    )
    syncer = HfRunSyncer(tmp_path, cfg, worker_fn=_test_worker)
    assert syncer.push_once() is True

    result = json.loads((tmp_path / "worker_result.json").read_text(encoding="utf-8"))
    assert result["pid"] != os.getpid()
    assert result["cuda"] == ""
    assert result["patterns"] == cfg.allow_patterns


def test_push_configs_async_spawns_subprocess_with_yaml_only(tmp_path: Path) -> None:
    """``push_configs_async`` spawns a real subprocess passing only ``['*.yaml']``."""
    cfg = HfSyncConfig(
        enabled=True,
        repo_id="org/helion",
        allow_patterns=["latest.pt", "*.yaml", "tb/**"],
    )
    syncer = HfRunSyncer(tmp_path, cfg, worker_fn=_test_worker)
    assert syncer.push_configs_async() is True

    result_path = tmp_path / "worker_result.json"
    deadline = time.time() + 10.0
    while not result_path.exists() and time.time() < deadline:
        time.sleep(0.05)

    assert result_path.exists()
    result = json.loads(result_path.read_text(encoding="utf-8"))
    assert result["pid"] != os.getpid()
    assert result["patterns"] == ["*.yaml"]


def test_push_once_returns_false_when_subprocess_fails(tmp_path: Path) -> None:
    """``push_once`` returns False cleanly when the upload subprocess exits non-zero."""
    cfg = HfSyncConfig(enabled=True, repo_id="org/helion")
    syncer = HfRunSyncer(tmp_path, cfg, worker_fn=_failing_worker)
    assert syncer.push_once() is False


def _slow_worker(
    folder_str: str,
    repo_id: str,
    path_in_repo: str,
    private: bool,
    allow_patterns: list[str],
) -> None:
    """Picklable subprocess worker that records its PID and sleeps for 30s."""
    (Path(folder_str) / "slow_pid.txt").write_text(str(os.getpid()), encoding="utf-8")
    time.sleep(30.0)


def test_stop_terminates_active_subprocess_promptly(tmp_path: Path) -> None:
    """``stop`` terminates an in-flight upload subprocess promptly without waiting 30s."""
    cfg = HfSyncConfig(enabled=True, repo_id="org/helion")
    syncer = HfRunSyncer(tmp_path, cfg, worker_fn=_slow_worker)
    assert syncer.trigger_push() is True

    pid_path = tmp_path / "slow_pid.txt"
    deadline = time.time() + 10.0
    while not pid_path.exists() and time.time() < deadline:
        time.sleep(0.05)
    assert pid_path.exists()

    start_time = time.monotonic()
    syncer.stop(final_push=False, join_timeout=2.0)
    elapsed = time.monotonic() - start_time

    assert elapsed < 3.0
    assert syncer._active_proc is None
    assert syncer._thread is None
    assert syncer._aux_threads == []


def test_hf_sync_config_defaults() -> None:
    """Spec: HfSyncConfig defaults to private=False and push_on_save=True."""
    cfg = HfSyncConfig()
    assert cfg.private is False
    assert cfg.push_on_save is True


@pytest.mark.parametrize("initial_cuda", [None, "0"])
def test_push_once_isolates_cuda_env_and_restores_parent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    initial_cuda: str | None,
) -> None:
    """Spec: push_once hides CUDA in the worker subprocess and restores parent env."""
    if initial_cuda is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", initial_cuda)

    cfg = HfSyncConfig(enabled=True, repo_id="org/helion")
    syncer = HfRunSyncer(tmp_path, cfg, worker_fn=_test_worker)
    assert syncer.push_once() is True

    result = json.loads((tmp_path / "worker_result.json").read_text(encoding="utf-8"))
    assert result["cuda"] == ""
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == initial_cuda
