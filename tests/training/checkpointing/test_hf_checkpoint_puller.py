"""Tests for HfCheckpointPuller missing repo_id and allow_patterns."""

from pathlib import Path
from typing import Any

import pytest

from helion.training.checkpointing.hf_checkpoint_puller import HfCheckpointPuller
from helion.training.engine.hf_sync_config import HfSyncConfig


def test_hf_sync_config_includes_dataloader_state() -> None:
    cfg = HfSyncConfig()
    assert "dataloader_state.json" in cfg.allow_patterns
    assert "latest.pt" in cfg.allow_patterns
    assert "tb/**" in cfg.allow_patterns


def test_hf_checkpoint_puller_skips_when_repo_id_unset(tmp_path: Path) -> None:
    puller = HfCheckpointPuller(tmp_path / "run", HfSyncConfig(repo_id=None))
    assert puller.pull_latest() is None


def test_pull_latest_uses_file_exists_and_avoids_starting_fresh_message(
    tmp_path: Path, monkeypatch: object
) -> None:
    """Spec 2.10: pull_latest uses api.file_exists (no list_repo_files) and non-misleading INFO."""
    from loguru import logger

    called: list[str] = []

    class _FakeApi:
        def __init__(self, token: object = None) -> None:
            pass

        def file_exists(self, repo_id: str, filename: str, repo_type: str = "model") -> bool:
            called.append(f"file_exists:{repo_id}:{filename}:{repo_type}")
            return False

        def list_repo_files(self, *args: object, **kwargs: object) -> list[str]:
            raise AssertionError("list_repo_files should not be called when file_exists exists")

    monkeypatch.setattr("huggingface_hub.HfApi", _FakeApi)  # type: ignore[attr-defined]

    messages: list[tuple[str, str]] = []
    hid = logger.add(lambda msg: messages.append((msg.record["level"].name, msg.record["message"])))
    try:
        puller = HfCheckpointPuller(tmp_path / "stage2_run", HfSyncConfig(repo_id="org/repo"))
        assert puller.pull_latest() is None
    finally:
        logger.remove(hid)

    assert called == ["file_exists:org/repo:stage2_run/latest.pt:model"]
    infos = [m for lvl, m in messages if lvl == "INFO"]
    assert any("No remote checkpoint found" in m for m in infos)
    assert not any("starting fresh" in m.lower() for _, m in messages)


def test_pull_latest_custom_path_in_repo_stages_and_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Spec 2.11: custom path_in_repo with slashes downloads via staging dir and cleans up."""
    checked: list[tuple[str, str, str]] = []
    downloaded: dict[str, Any] = {}

    class _FakeApi:
        def __init__(self, token: Any = None) -> None:
            pass

        def file_exists(self, repo_id: str, filename: str, repo_type: str = "model") -> bool:
            checked.append((repo_id, filename, repo_type))
            return True

    def _fake_snapshot_download(**kwargs: Any) -> str:
        downloaded.update(kwargs)
        nested = Path(kwargs["local_dir"]) / "custom_remote_run"
        (nested / "tb").mkdir(parents=True, exist_ok=True)
        (nested / "latest.pt").write_bytes(b"ckpt-payload")
        (nested / "dataloader_state.json").write_text('{"latest_step": 12}', encoding="utf-8")
        (nested / "tb" / "events.out").write_bytes(b"tb-events")
        return str(kwargs["local_dir"])

    monkeypatch.setattr("huggingface_hub.HfApi", _FakeApi)
    monkeypatch.setattr("huggingface_hub.snapshot_download", _fake_snapshot_download)

    out_dir = tmp_path / "local_stage2_run"
    cfg = HfSyncConfig(repo_id="org/repo", path_in_repo="/custom_remote_run/")
    puller = HfCheckpointPuller(out_dir, cfg)
    result = puller.pull_latest()

    assert puller.path_in_repo == "custom_remote_run"
    assert checked == [("org/repo", "custom_remote_run/latest.pt", "model")]
    assert downloaded["local_dir"] == str(out_dir / ".hf_pull_tmp")
    assert downloaded["allow_patterns"] == [
        "custom_remote_run/latest.pt",
        "custom_remote_run/dataloader_state.json",
        "custom_remote_run/tb/**",
    ]
    assert result == out_dir / "latest.pt"
    assert (out_dir / "latest.pt").read_bytes() == b"ckpt-payload"
    assert (out_dir / "dataloader_state.json").read_text(encoding="utf-8") == '{"latest_step": 12}'
    assert (out_dir / "tb" / "events.out").read_bytes() == b"tb-events"
    assert not (out_dir / ".hf_pull_tmp").exists()
    assert not (out_dir / "custom_remote_run").exists()
