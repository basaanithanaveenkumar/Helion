"""Unit tests for RaceLauncher registry entry, commands, SSH parsing, and stop safety."""

from helion.cloud.race.race_cli_runner import RaceCliRunner
from helion.cloud.race.race_config import RaceConfig
from helion.cloud.race.race_launcher import RaceLauncher
from helion.core.registry import LAUNCHERS


def test_race_launcher_registered_and_builds_deploy_command() -> None:
    """RaceLauncher registers under 'race' and builds valid race deploy argv."""
    assert LAUNCHERS.get("race") is RaceLauncher
    cfg = RaceConfig(
        gpu_slice_id=23,
        template_id=1,
        pod_name="h200-test",
        disk_gb=120,
        storage_ids=[12, 15],
    )
    launcher = RaceLauncher(config=cfg, dry_run=True)
    assert launcher.build_deploy_command() == [
        "race", "deploy",
        "--gpu", "23",
        "--template", "1",
        "--disk", "120",
        "--name", "h200-test",
        "--storage", "12,15",
    ]


def test_race_launcher_parses_ssh_endpoint() -> None:
    """parse_ssh_endpoint extracts host and port from race status output."""
    text = "Status: RUNNING\nSSH: ssh -p 32768 root@45.195.90.155\n"
    assert RaceLauncher.parse_ssh_endpoint(text) == ("45.195.90.155", 32768)
    assert RaceLauncher.parse_ssh_endpoint("Status: DEPLOYING") is None


def test_race_launcher_stop_syncs_before_pause_and_terminate() -> None:
    """stop() always runs scp sync before pause/terminate."""
    cfg = RaceConfig(
        gpu_slice_id=17,
        template_id=1,
        ssh_host="45.195.90.155",
        ssh_port=32768,
        pause_on_stop=True,
    )
    runner = RaceCliRunner(dry_run=True)
    launcher = RaceLauncher(config=cfg, runner=runner)
    launcher.stop(pod_id="pod-42")
    assert runner.history[0][:4] == ["scp", "-r", "-P", "32768"]
    assert runner.history[1] == ["race", "pause", "pod-42"]

    cfg_term = cfg.model_copy(update={"pause_on_stop": False})
    runner2 = RaceCliRunner(dry_run=True)
    RaceLauncher(config=cfg_term, runner=runner2).stop(pod_id="pod-42")
    assert runner2.history[0][:4] == ["scp", "-r", "-P", "32768"]
    assert runner2.history[1] == ["race", "terminate", "pod-42", "--yes"]
