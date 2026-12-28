"""Unit tests for the ``helion-hf-push`` manual Hugging Face upload CLI."""

from __future__ import annotations

from pathlib import Path

import pytest

from helion.cli.hf_push import main
from helion.training.engine.hf_run_syncer import HfRunSyncer


def test_hf_push_uploads_existing_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Valid --output-dir invokes HfRunSyncer.push_once and returns 0."""
    run_dir = tmp_path / "helion_700m_run"
    run_dir.mkdir()
    (run_dir / "latest.pt").write_bytes(b"ckpt")
    captured: list[tuple[Path, str, str, bool]] = []

    def _fake_push(self: HfRunSyncer) -> bool:
        captured.append(
            (self.output_dir, self.config.repo_id, self.path_in_repo, self.config.private)
        )
        return True

    monkeypatch.setattr(HfRunSyncer, "push_once", _fake_push)
    code = main([
        "--output-dir", str(run_dir),
        "--repo-id", "org/demo",
        "--path-in-repo", "custom_name",
    ])
    assert code == 0
    assert captured == [(run_dir, "org/demo", "custom_name", True)]


def test_hf_push_returns_nonzero_on_missing_directory(tmp_path: Path) -> None:
    """Missing --output-dir fails cleanly through ExceptionHandler."""
    missing = tmp_path / "does_not_exist"
    assert main(["--output-dir", str(missing)]) == 2


def test_hf_push_returns_nonzero_when_upload_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Upload failure returns exit code 1."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    monkeypatch.setattr(HfRunSyncer, "push_once", lambda self: False)
    assert main(["--output-dir", str(run_dir), "--public"]) == 1
