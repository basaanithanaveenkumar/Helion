"""Unit tests for ``HfRunSyncer``."""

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
    assert calls[0][3] is True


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
    assert calls[0] == (tmp_path, "org/helion", tmp_path.name, True, ["*.yaml"])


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
