"""Unit tests for ``GcsSync`` two-hop remote->GCS->local synchronization (Spec §5 M5)."""

import shlex
from pathlib import Path

from helion.cloud.gcp.gcloud_runner import GcloudRunner
from helion.cloud.gcp.gcp_config import GcpConfig
from helion.cloud.gcp.gcs_sync import GcsSync


def _make_config(local_output_dir: Path, *, remote_repo_dir: str = "/opt/helion") -> GcpConfig:
    """Build a deterministic ``GcpConfig`` targeting ``local_output_dir``."""
    return GcpConfig(
        project_id="helion-test-proj",
        zone="us-central1-a",
        instance_name="helion-sync-vm",
        gcs_bucket="helion-sync-bucket",
        remote_repo_dir=remote_repo_dir,
        remote_output_dir="outputs/runs",
        local_output_dir=str(local_output_dir),
    )


def test_push_remote_to_gcs_runs_ssh_rsync(tmp_path: Path) -> None:
    """Verify ``push_remote_to_gcs`` SSHes into the VM and rsyncs remote outputs to GCS."""
    config = _make_config(tmp_path / "local_runs")
    runner = GcloudRunner(dry_run=True)
    syncer = GcsSync(runner)

    command = syncer.push_remote_to_gcs(config)
    joined = " ".join(command)

    assert runner.history == [command]
    assert command[:3] == ["gcloud", "compute", "ssh"]
    assert config.instance_name in joined
    assert config.project_id in joined
    assert config.zone in joined
    assert "/opt/helion/outputs/runs" in joined
    assert config.gcs_run_uri() in joined
    assert "rsync" in joined


def test_push_remote_to_gcs_shell_quotes_remote_path_with_spaces(tmp_path: Path) -> None:
    """Verify ``push_remote_to_gcs`` safely shell-quotes ``remote_repo_dir`` containing spaces."""
    config = _make_config(tmp_path / "local_runs", remote_repo_dir="/opt/helion space dir")
    runner = GcloudRunner(dry_run=True)
    command = GcsSync(runner).push_remote_to_gcs(config)

    assert shlex.quote("/opt/helion space dir/outputs/runs") in " ".join(command)


def test_pull_gcs_to_local_creates_dir_and_runs_recursive_rsync(tmp_path: Path) -> None:
    """Verify ``pull_gcs_to_local`` creates ``local_output_dir`` and calls ``storage rsync``."""
    local_dir = tmp_path / "nested" / "outputs" / "runs"
    assert not local_dir.exists()

    config = _make_config(local_dir)
    runner = GcloudRunner(dry_run=True)
    syncer = GcsSync(runner)

    command = syncer.pull_gcs_to_local(config)

    assert local_dir.is_dir()
    assert runner.history == [command]
    assert command[:3] == ["gcloud", "storage", "rsync"]
    assert "--recursive" in command
    assert config.gcs_run_uri() in command
    assert str(local_dir) in command


def test_download_outputs_executes_push_then_pull_in_order(tmp_path: Path) -> None:
    """Verify ``download_outputs`` runs remote->GCS push strictly before GCS->local pull."""
    local_dir = tmp_path / "artifacts" / "runs"
    config = _make_config(local_dir)
    runner = GcloudRunner(dry_run=True)
    syncer = GcsSync(runner)

    commands = syncer.download_outputs(config)

    assert len(commands) == 2
    assert runner.history == commands
    assert commands[0][:3] == ["gcloud", "compute", "ssh"]
    assert commands[1][:3] == ["gcloud", "storage", "rsync"]
    assert "--recursive" in commands[1]
    assert local_dir.is_dir()
