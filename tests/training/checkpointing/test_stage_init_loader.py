"""Unit tests for StageInitLoader, TrainConfig HF-init validation, and cli/train priority."""

import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch
from pydantic import ValidationError

from helion.training.checkpointing.partial_checkpoint_loader import PartialCheckpointLoader
from helion.training.checkpointing.stage_init_loader import StageInitLoader
from helion.training.engine.hf_sync_config import HfSyncConfig
from helion.training.engine.train_config import TrainConfig


class _FakeLoader:
    """Minimal loader recording load_state_dict calls."""

    def __init__(self) -> None:
        self.dataset: Any = None
        self.loaded_state: dict[str, Any] | None = None

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.loaded_state = dict(state)


def test_pull_hf_init_downloads_only_latest_and_dataloader_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Spec 2.7: pull_hf_init pulls only latest.pt & dataloader_state.json into _init_source/."""
    captured: dict[str, Any] = {}

    class _FakeHfApi:
        def __init__(self, token: Any = None) -> None:
            self.token = token

        def file_exists(self, repo_id: str, filename: str, repo_type: str = "model") -> bool:
            return filename.endswith("latest.pt")

    def _fake_snapshot_download(**kwargs: Any) -> str:
        captured.update(kwargs)
        local_dir = Path(kwargs["local_dir"])
        target_dir = local_dir / "stage1_run"
        target_dir.mkdir(parents=True, exist_ok=True)
        (target_dir / "latest.pt").write_bytes(b"ckpt")
        (target_dir / "dataloader_state.json").write_text("{}", encoding="utf-8")
        return str(local_dir)

    monkeypatch.setattr("huggingface_hub.HfApi", _FakeHfApi)
    monkeypatch.setattr("huggingface_hub.snapshot_download", _fake_snapshot_download)

    out_dir = tmp_path / "stage2_run"
    hf_sync = HfSyncConfig(enabled=True, repo_id="org/helion-ckpts")
    pulled = StageInitLoader.pull_hf_init(out_dir, hf_sync, "stage1_run")

    assert pulled == out_dir / "_init_source" / "latest.pt"
    assert pulled.is_file()
    assert not (out_dir / "latest.pt").exists()
    allow = captured.get("allow_patterns", [])
    assert any("latest.pt" in p for p in allow)
    assert any("dataloader_state.json" in p for p in allow)
    assert not any("tb" in p for p in allow)


def test_pull_hf_init_returns_none_on_missing_repo_file_or_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Spec 2.7: pull_hf_init returns None cleanly on missing repo_id, missing file, or error."""
    out_dir = tmp_path / "run"
    assert (
        StageInitLoader.pull_hf_init(out_dir, HfSyncConfig(enabled=True, repo_id=""), "s1") is None
    )

    class _MissingApi:
        def __init__(self, token: Any = None) -> None:
            pass

        def file_exists(self, repo_id: str, filename: str, repo_type: str = "model") -> bool:
            return False

    monkeypatch.setattr("huggingface_hub.HfApi", _MissingApi)
    hf_sync = HfSyncConfig(enabled=True, repo_id="org/helion-ckpts")
    assert StageInitLoader.pull_hf_init(out_dir, hf_sync, "s1") is None

    class _ExplodingApi:
        def __init__(self, token: Any = None) -> None:
            pass

        def file_exists(self, repo_id: str, filename: str, repo_type: str = "model") -> bool:
            raise RuntimeError("network down")

    monkeypatch.setattr("huggingface_hub.HfApi", _ExplodingApi)
    assert StageInitLoader.pull_hf_init(out_dir, hf_sync, "s1") is None


def test_load_loader_state_prefers_sidecar_then_ckpt_then_none(tmp_path: Path) -> None:
    """Spec 2.7: load_loader_state prefers dataloader_state.json, falls back to ckpt['loader']."""
    init_dir = tmp_path / "_init_source"
    init_dir.mkdir()
    init_path = init_dir / "latest.pt"
    torch.save({"loader": {"epoch": 1, "step": 100}}, init_path)

    # Fallback to ckpt['loader'] when sidecar absent.
    fallback = StageInitLoader.load_loader_state(init_path)
    assert fallback is not None
    assert fallback["step"] == 100

    # Sidecar takes precedence when present.
    sidecar = init_dir / "dataloader_state.json"
    sidecar.write_text(
        json.dumps({"epoch": 2, "step": 12000, "producer_state": {"k": 1}}),
        encoding="utf-8",
    )
    from_sidecar = StageInitLoader.load_loader_state(init_path)
    assert from_sidecar is not None
    assert from_sidecar["step"] == 12000

    # Neither sidecar nor ckpt['loader'] -> None.
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    empty_ckpt = empty_dir / "latest.pt"
    torch.save({"model": {}}, empty_ckpt)
    assert StageInitLoader.load_loader_state(empty_ckpt) is None


def test_seed_rolling_cache_and_restore_loader_rebased_flag(tmp_path: Path) -> None:
    """Spec 2.7: seed_rolling_cache seeds empty manifest; restore_loader honors rebased flag."""
    init_dir = tmp_path / "_init_source"
    init_dir.mkdir()
    init_path = init_dir / "latest.pt"
    torch.save(
        {
            "loader": {
                "epoch": 1,
                "step": 12000,
                "producer_state": {"stream_idx": 3, "doc_offset": 42},
            }
        },
        init_path,
    )

    cache_dir = tmp_path / "rolling_cache"
    cache_dir.mkdir()
    seeded = StageInitLoader.seed_rolling_cache(init_path, cache_dir, seq_len=16)
    assert seeded is True
    assert (cache_dir / "interleave_state.json").is_file()

    # Non-empty manifest -> returns False.
    (cache_dir / "manifest.jsonl").write_text(
        json.dumps({"shard_id": 0, "status": "ready", "num_tokens": 100}) + "\n",
        encoding="utf-8",
    )
    assert StageInitLoader.seed_rolling_cache(init_path, cache_dir, seq_len=16) is False

    # Missing producer_state -> returns False.
    no_prod = tmp_path / "no_prod"
    no_prod.mkdir()
    no_prod_ckpt = no_prod / "latest.pt"
    torch.save({"loader": {"epoch": 0, "step": 5}}, no_prod_ckpt)
    fresh_cache = tmp_path / "fresh_cache"
    fresh_cache.mkdir()
    assert StageInitLoader.seed_rolling_cache(no_prod_ckpt, fresh_cache, seq_len=16) is False

    # restore_loader with rebased_fresh_cache=True forces step=0 even though manifest now exists.
    loader_rebased = _FakeLoader()
    assert (
        StageInitLoader.restore_loader(loader_rebased, init_path, rebased_fresh_cache=True) is True
    )
    assert loader_rebased.loaded_state is not None
    assert loader_rebased.loaded_state["step"] == 0
    assert loader_rebased.loaded_state["epoch"] == 1
    assert loader_rebased.loaded_state["producer_state"] == {"stream_idx": 3, "doc_offset": 42}

    # restore_loader with rebased_fresh_cache=False preserves step=12000.
    loader_exact = _FakeLoader()
    assert (
        StageInitLoader.restore_loader(loader_exact, init_path, rebased_fresh_cache=False) is True
    )
    assert loader_exact.loaded_state is not None
    assert loader_exact.loaded_state["step"] == 12000

    # Missing loader state -> returns False.
    empty_ckpt = tmp_path / "empty.pt"
    torch.save({"model": {}}, empty_ckpt)
    assert StageInitLoader.restore_loader(_FakeLoader(), empty_ckpt) is False


def test_train_config_init_from_hf_path_validation() -> None:
    """Spec 2.7: rejects init_from_hf_path+resume_from and self-overwrite when hf_sync enabled."""
    with pytest.raises(ValidationError):
        TrainConfig(init_from_hf_path="stage1_run", resume_from="/tmp/latest.pt")

    with pytest.raises(ValidationError):
        TrainConfig(
            output_dir="outputs/runs/stage1_run",
            init_from_hf_path="stage1_run",
            hf_sync=HfSyncConfig(enabled=True, repo_id="org/repo"),
        )

    with pytest.raises(ValidationError):
        TrainConfig(
            output_dir="outputs/runs/stage2_run",
            init_from_hf_path="/stage1_run/",
            hf_sync=HfSyncConfig(enabled=True, repo_id="org/repo", path_in_repo="stage1_run"),
        )

    # Allowed when hf_sync is disabled or points to a different path.
    cfg_disabled = TrainConfig(
        output_dir="outputs/runs/stage1_run",
        init_from_hf_path="stage1_run",
        hf_sync=HfSyncConfig(enabled=False),
    )
    assert cfg_disabled.init_from_hf_path == "stage1_run"

    cfg_diff = TrainConfig(
        output_dir="outputs/runs/stage2_run",
        init_from_hf_path="stage1_run",
        hf_sync=HfSyncConfig(enabled=True, repo_id="org/repo"),
    )
    assert cfg_diff.init_from_hf_path == "stage1_run"


def test_cli_train_resolution_priority(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Spec 2.7: cli/train resolves local Stage 2 > remote Stage 2 > Stage 1 HF seed."""
    from helion.cli import train as train_cli

    calls: list[str] = []

    def _spy_pull_latest(self: Any) -> Path | None:
        calls.append("pull_latest")
        return None

    def _spy_pull_hf_init(
        output_dir: str | Path, hf_sync: HfSyncConfig, source_path_in_repo: str
    ) -> Path | None:
        calls.append("pull_hf_init")
        target = Path(output_dir) / "_init_source" / "latest.pt"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"seed")
        return target

    monkeypatch.setattr(
        "helion.training.checkpointing.hf_checkpoint_puller.HfCheckpointPuller.pull_latest",
        _spy_pull_latest,
    )
    monkeypatch.setattr(StageInitLoader, "pull_hf_init", staticmethod(_spy_pull_hf_init))

    # Case 1: local Stage 2 latest.pt exists + auto_resume=True -> neither HF puller called.
    out_local = tmp_path / "stage2_local"
    out_local.mkdir()
    (out_local / "latest.pt").write_bytes(b"local")
    cfg_local = TrainConfig(
        output_dir=str(out_local),
        auto_resume=True,
        auto_resume_from_hf=True,
        init_from_hf_path="stage1_run",
        hf_sync=HfSyncConfig(enabled=True, repo_id="org/repo"),
    )
    resolved_local = train_cli._resolve_checkpoint_source(cfg_local, model=None)
    assert calls == []
    assert resolved_local.init_from is None

    # Case 2: remote Stage 2 exists -> resumes Stage 2, does NOT call pull_hf_init.
    out_remote = tmp_path / "stage2_remote"
    out_remote.mkdir()
    remote_ckpt = out_remote / "latest.pt"

    def _found_pull_latest(self: Any) -> Path | None:
        calls.append("pull_latest")
        remote_ckpt.write_bytes(b"remote")
        return remote_ckpt

    monkeypatch.setattr(
        "helion.training.checkpointing.hf_checkpoint_puller.HfCheckpointPuller.pull_latest",
        _found_pull_latest,
    )
    cfg_remote = TrainConfig(
        output_dir=str(out_remote),
        auto_resume=True,
        auto_resume_from_hf=True,
        init_from_hf_path="stage1_run",
        hf_sync=HfSyncConfig(enabled=True, repo_id="org/repo"),
    )
    resolved_remote = train_cli._resolve_checkpoint_source(cfg_remote, model=None)
    assert calls == ["pull_latest"]
    assert resolved_remote.resume_from == str(remote_ckpt) or resolved_remote.init_from == str(
        remote_ckpt
    )

    # Case 3: neither local nor remote Stage 2 exists -> calls pull_hf_init, sets init_from.
    calls.clear()
    monkeypatch.setattr(
        "helion.training.checkpointing.hf_checkpoint_puller.HfCheckpointPuller.pull_latest",
        _spy_pull_latest,
    )
    out_seed = tmp_path / "stage2_seed"
    out_seed.mkdir()
    cfg_seed = TrainConfig(
        output_dir=str(out_seed),
        auto_resume=True,
        auto_resume_from_hf=True,
        init_from_hf_path="stage1_run",
        hf_sync=HfSyncConfig(enabled=True, repo_id="org/repo"),
    )
    resolved_seed = train_cli._resolve_checkpoint_source(cfg_seed, model=None)
    assert calls == ["pull_latest", "pull_hf_init"]
    assert resolved_seed.init_from == str(out_seed / "_init_source" / "latest.pt")
    assert resolved_seed.init_from_hf_path is None


def test_pull_hf_init_logs_info_before_snapshot_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Spec 2.10: pull_hf_init emits INFO naming repo_id/source_path before snapshot_download."""
    from loguru import logger

    events: list[str] = []

    class _FakeApi:
        def __init__(self, token: Any = None) -> None:
            pass

        def file_exists(self, repo_id: str, filename: str, repo_type: str = "model") -> bool:
            return True

    def _fake_download(**kwargs: Any) -> str:
        events.append("snapshot_download")
        local_dir = Path(kwargs["local_dir"])
        target = local_dir / "stage1_src"
        target.mkdir(parents=True, exist_ok=True)
        (target / "latest.pt").write_bytes(b"ckpt")
        return str(local_dir)

    monkeypatch.setattr("huggingface_hub.HfApi", _FakeApi)
    monkeypatch.setattr("huggingface_hub.snapshot_download", _fake_download)

    hid = logger.add(
        lambda msg: events.append(f"{msg.record['level'].name}:{msg.record['message']}")
    )
    try:
        out_dir = tmp_path / "stage2"
        hf_sync = HfSyncConfig(enabled=True, repo_id="org/helion")
        pulled = StageInitLoader.pull_hf_init(out_dir, hf_sync, "stage1_src")
    finally:
        logger.remove(hid)

    assert pulled == out_dir / "_init_source" / "latest.pt"
    dl_idx = events.index("snapshot_download")
    info_before = [e for e in events[:dl_idx] if e.startswith("INFO:")]
    assert any("org/helion" in e and "stage1_src" in e for e in info_before)


def test_resolve_checkpoint_source_fail_fast_and_mutual_exclusion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Spec 2.10: fail-fast FileNotFoundError on missing HF init; clears init_from_hf_path."""
    from helion.cli import train as train_cli

    monkeypatch.setattr(
        "helion.training.checkpointing.hf_checkpoint_puller.HfCheckpointPuller.pull_latest",
        lambda self: None,
    )
    monkeypatch.setattr(StageInitLoader, "pull_hf_init", staticmethod(lambda *a, **kw: None))

    out_fail = tmp_path / "stage2_fail"
    out_fail.mkdir()
    cfg_fail = TrainConfig(
        output_dir=str(out_fail),
        auto_resume=True,
        auto_resume_from_hf=True,
        init_from_hf_path="stage1_missing",
        hf_sync=HfSyncConfig(enabled=True, repo_id="org/helion-repo"),
    )
    with pytest.raises(FileNotFoundError) as exc_info:
        train_cli._resolve_checkpoint_source(cfg_fail, model=None)
    err_msg = str(exc_info.value)
    assert "org/helion-repo" in err_msg
    assert "stage1_missing" in err_msg
    assert "HF_TOKEN" in err_msg

    # (a) Local Stage 2 latest.pt exists -> sets resume_from, clears init_from_hf_path.
    out_local = tmp_path / "stage2_local_hygiene"
    out_local.mkdir()
    local_latest = out_local / "latest.pt"
    local_latest.write_bytes(b"local")
    cfg_local = TrainConfig(
        output_dir=str(out_local),
        auto_resume=True,
        auto_resume_from_hf=True,
        init_from_hf_path="stage1_src",
        hf_sync=HfSyncConfig(enabled=True, repo_id="org/helion-repo"),
    )
    res_local = train_cli._resolve_checkpoint_source(cfg_local, model=None)
    assert res_local.resume_from == str(local_latest)
    assert res_local.init_from_hf_path is None
    TrainConfig.model_validate(res_local.model_dump(by_alias=True))

    # (b) Remote Stage 2 exists -> clears init_from_hf_path.
    out_remote = tmp_path / "stage2_remote_hygiene"
    out_remote.mkdir()
    remote_latest = out_remote / "latest.pt"
    remote_latest.write_bytes(b"remote")
    monkeypatch.setattr(
        "helion.training.checkpointing.hf_checkpoint_puller.HfCheckpointPuller.pull_latest",
        lambda self: remote_latest,
    )
    cfg_remote = TrainConfig(
        output_dir=str(out_remote),
        auto_resume=True,
        auto_resume_from_hf=True,
        init_from_hf_path="stage1_src",
        hf_sync=HfSyncConfig(enabled=True, repo_id="org/helion-repo"),
    )
    res_remote = train_cli._resolve_checkpoint_source(cfg_remote, model=None)
    assert res_remote.resume_from == str(remote_latest) or res_remote.init_from == str(
        remote_latest
    )
    assert res_remote.init_from_hf_path is None
    TrainConfig.model_validate(res_remote.model_dump(by_alias=True))

    # (c) Explicit init_from already set -> clears init_from_hf_path without calling HF pullers.
    puller_called = False

    def _forbid(*_a: Any, **_kw: Any) -> Any:
        nonlocal puller_called
        puller_called = True
        return None

    monkeypatch.setattr(
        "helion.training.checkpointing.hf_checkpoint_puller.HfCheckpointPuller.pull_latest",
        _forbid,
    )
    monkeypatch.setattr(StageInitLoader, "pull_hf_init", staticmethod(_forbid))
    explicit_ckpt = tmp_path / "explicit.pt"
    explicit_ckpt.write_bytes(b"explicit")
    cfg_explicit = TrainConfig(
        output_dir=str(tmp_path / "stage2_explicit"),
        init_from=str(explicit_ckpt),
        init_from_hf_path="stage1_src",
        hf_sync=HfSyncConfig(enabled=True, repo_id="org/helion-repo"),
    )
    res_explicit = train_cli._resolve_checkpoint_source(cfg_explicit, model=None)
    assert puller_called is False
    assert res_explicit.init_from == str(explicit_ckpt)
    assert res_explicit.init_from_hf_path is None
    TrainConfig.model_validate(res_explicit.model_dump(by_alias=True))


def test_seed_rolling_cache_from_checkpoint_and_trainer_restore_rebase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Spec 2.10: _seed_rolling_cache_from_checkpoint uses sidecar/manifest; _restore rebases."""
    from helion.cli import train as train_cli
    from helion.training.engine.trainer import Trainer

    ckpt_dir = tmp_path / "ckpt_dir"
    ckpt_dir.mkdir()
    ckpt_path = ckpt_dir / "latest.pt"
    ckpt_path.write_bytes(b"not-a-torch-file")
    (ckpt_dir / "dataloader_state.json").write_text(
        json.dumps({"epoch": 1, "step": 5000, "producer_state": {"stream_idx": 2}}),
        encoding="utf-8",
    )

    cache_dir = tmp_path / "rolling_cache"
    cache_dir.mkdir()
    cfg = TrainConfig(
        output_dir=str(tmp_path / "out"),
        resume_from=str(ckpt_path),
        train_cache_dir=str(cache_dir),
        seq_len=16,
        hf_sync=HfSyncConfig(enabled=False),
    )

    # Empty manifest -> seeds from sidecar without needing torch.load, returns True.
    assert train_cli._seed_rolling_cache_from_checkpoint(cfg) is True
    assert (cache_dir / "interleave_state.json").is_file()

    # Non-empty manifest -> returns False.
    (cache_dir / "manifest.jsonl").write_text(
        json.dumps({"shard_id": 0, "status": "ready", "num_tokens": 100}) + "\n",
        encoding="utf-8",
    )
    assert train_cli._seed_rolling_cache_from_checkpoint(cfg) is False

    # Trainer._restore rebases step=0 when _helion_rebased_fresh_cache=True (sidecar + ckpt paths).
    model = torch.nn.Linear(4, 4)
    real_ckpt_dir = tmp_path / "real_ckpt"
    real_ckpt_dir.mkdir()
    real_ckpt = real_ckpt_dir / "latest.pt"

    # Path A: ckpt["loader"] fallback (no sidecar).
    loader_a = _FakeLoader()
    loader_a._helion_rebased_fresh_cache = True  # type: ignore[attr-defined]
    trainer_a = Trainer(
        TrainConfig(output_dir=str(real_ckpt_dir), hf_sync=HfSyncConfig(enabled=False)),
        model,
        loader_a,  # type: ignore[arg-type]
        device="cpu",
    )
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": trainer_a.optimizer.state_dict(),
            "step": 42,
            "loader": {"epoch": 3, "step": 9999, "producer_state": {"k": 1}},
        },
        real_ckpt,
    )
    trainer_a._restore(real_ckpt)
    assert loader_a.loaded_state is not None
    assert loader_a.loaded_state["step"] == 0
    assert loader_a.loaded_state["epoch"] == 3

    # Path B: sidecar dataloader_state.json present.
    (real_ckpt_dir / "dataloader_state.json").write_text(
        json.dumps(
            {
                "latest_step": 42,
                "epoch": 4,
                "loader_step": 8888,
                "loader_state": {"epoch": 4, "step": 8888, "producer_state": {"k": 2}},
            }
        ),
        encoding="utf-8",
    )
    loader_b = _FakeLoader()
    loader_b._helion_rebased_fresh_cache = True  # type: ignore[attr-defined]
    trainer_b = Trainer(
        TrainConfig(output_dir=str(real_ckpt_dir), hf_sync=HfSyncConfig(enabled=False)),
        model,
        loader_b,  # type: ignore[arg-type]
        device="cpu",
    )
    trainer_b._restore(real_ckpt)
    assert loader_b.loaded_state is not None
    assert loader_b.loaded_state["step"] == 0
    assert loader_b.loaded_state["epoch"] == 4


def test_pull_hf_init_reuses_existing_local_checkpoint_without_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Spec 2.11: pull_hf_init returns existing _init_source/latest.pt without calling HF."""

    class _ForbiddenApi:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise AssertionError("HfApi should not be called when _init_source/latest.pt exists")

    def _forbidden_download(*args: Any, **kwargs: Any) -> str:
        raise AssertionError("snapshot_download should not be called when cached locally")

    monkeypatch.setattr("huggingface_hub.HfApi", _ForbiddenApi)
    monkeypatch.setattr("huggingface_hub.snapshot_download", _forbidden_download)

    out_dir = tmp_path / "stage2_reuse"
    existing = out_dir / "_init_source" / "latest.pt"
    existing.parent.mkdir(parents=True)
    existing.write_bytes(b"cached-stage1")

    hf_sync = HfSyncConfig(enabled=True, repo_id="org/helion")
    pulled = StageInitLoader.pull_hf_init(out_dir, hf_sync, "stage1_run")

    assert pulled == existing
    assert pulled.read_bytes() == b"cached-stage1"


def test_trainer_restore_preserves_loader_step_when_not_rebased(tmp_path: Path) -> None:
    """Spec 2.11 (#7 Minor #4): _restore with _helion_rebased_fresh_cache=False keeps steps."""
    from helion.training.engine.trainer import Trainer

    model = torch.nn.Linear(4, 4)
    ckpt_dir = tmp_path / "preserve_ckpt"
    ckpt_dir.mkdir()
    ckpt_path = ckpt_dir / "latest.pt"

    # Path A: ckpt["loader"] fallback (no sidecar) preserves step=9999.
    loader_a = _FakeLoader()
    loader_a._helion_rebased_fresh_cache = False  # type: ignore[attr-defined]
    trainer_a = Trainer(
        TrainConfig(output_dir=str(ckpt_dir), hf_sync=HfSyncConfig(enabled=False)),
        model,
        loader_a,  # type: ignore[arg-type]
        device="cpu",
    )
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": trainer_a.optimizer.state_dict(),
            "step": 42,
            "loader": {"epoch": 3, "step": 9999, "producer_state": {"k": 1}},
        },
        ckpt_path,
    )
    assert trainer_a._restore(ckpt_path) == 42
    assert loader_a.loaded_state is not None
    assert loader_a.loaded_state["step"] == 9999
    assert loader_a.loaded_state["epoch"] == 3

    # Path B: sidecar dataloader_state.json present preserves step=8888.
    (ckpt_dir / "dataloader_state.json").write_text(
        json.dumps(
            {
                "latest_step": 42,
                "epoch": 4,
                "loader_step": 8888,
                "loader_state": {"epoch": 4, "step": 8888, "producer_state": {"k": 2}},
            }
        ),
        encoding="utf-8",
    )
    loader_b = _FakeLoader()
    loader_b._helion_rebased_fresh_cache = False  # type: ignore[attr-defined]
    trainer_b = Trainer(
        TrainConfig(output_dir=str(ckpt_dir), hf_sync=HfSyncConfig(enabled=False)),
        model,
        loader_b,  # type: ignore[arg-type]
        device="cpu",
    )
    assert trainer_b._restore(ckpt_path) == 42
    assert loader_b.loaded_state is not None
    assert loader_b.loaded_state["step"] == 8888
    assert loader_b.loaded_state["epoch"] == 4


def test_should_resume_hf_checkpoint_uses_mmap_and_falls_back_on_type_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Spec 2.11: _should_resume_hf_checkpoint passes mmap=True and falls back on TypeError."""
    from helion.cli import train as train_cli

    model = torch.nn.Linear(4, 3)
    ckpt_path = tmp_path / "latest.pt"
    torch.save({"model": model.state_dict()}, ckpt_path)

    real_load = torch.load
    calls: list[dict[str, Any]] = []

    def _spy_load(*args: Any, **kwargs: Any) -> Any:
        calls.append(dict(kwargs))
        return real_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", _spy_load)
    assert train_cli._should_resume_hf_checkpoint(ckpt_path, model) is True
    assert len(calls) == 1
    assert calls[0]["map_location"] == "cpu"
    assert calls[0]["weights_only"] is True
    assert calls[0]["mmap"] is True

    # Fallback path: torch.load raises TypeError when mmap=True is supplied.
    fallback_calls: list[dict[str, Any]] = []

    def _no_mmap_load(*args: Any, **kwargs: Any) -> Any:
        fallback_calls.append(dict(kwargs))
        if kwargs.get("mmap"):
            raise TypeError("unexpected keyword argument 'mmap'")
        return real_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", _no_mmap_load)
    assert train_cli._should_resume_hf_checkpoint(ckpt_path, model) is True
    assert len(fallback_calls) == 2
    assert fallback_calls[0].get("mmap") is True
    assert "mmap" not in fallback_calls[1]
    assert fallback_calls[1]["map_location"] == "cpu"
    assert fallback_calls[1]["weights_only"] is True


def test_partial_checkpoint_loader_uses_mmap_on_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Spec 2.11: PartialCheckpointLoader.load_from_file(..., map_location='cpu') uses mmap=True."""
    src_model = torch.nn.Linear(4, 3)
    dst_model = torch.nn.Linear(4, 3)
    with torch.no_grad():
        dst_model.weight.zero_()
        dst_model.bias.zero_()
    ckpt_path = tmp_path / "init.pt"
    torch.save({"model": src_model.state_dict()}, ckpt_path)

    real_load = torch.load
    calls: list[dict[str, Any]] = []

    def _spy_load(*args: Any, **kwargs: Any) -> Any:
        calls.append(dict(kwargs))
        return real_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", _spy_load)
    report = PartialCheckpointLoader.load_from_file(dst_model, ckpt_path, map_location="cpu")

    assert len(calls) == 1
    assert calls[0]["map_location"] == "cpu"
    assert calls[0]["weights_only"] is True
    assert calls[0]["mmap"] is True
    assert report["matched"] == sorted(dst_model.state_dict().keys())
    assert torch.allclose(dst_model.weight, src_model.weight)


def test_seed_rolling_cache_rebases_overbuffered_state_and_preserves_normal_or_legacy(
    tmp_path: Path,
) -> None:
    """Spec 2.13: seed_rolling_cache scales >2x over-buffered state and keeps <=2x/None intact."""
    seq_len, batch_size, loader_step = 8192, 2, 12_000
    consumed_tokens = loader_step * batch_size * (seq_len + 1)
    emitted_total = 37_708_000_000
    orig_emitted = {"fineweb_edu": 20_000_000_000, "swallow_code_v2": 17_708_000_000}
    orig_repeats = {"fineweb_edu": 2, "swallow_code_v2": 1}
    orig_docs = {"fineweb_edu": 25_000_000, "swallow_code_v2": 15_000_000}
    orig_raw_rows = {"fineweb_edu": 30_000_000, "swallow_code_v2": 18_000_000}

    over_dir = tmp_path / "over_src"
    over_dir.mkdir()
    over_ckpt = over_dir / "latest.pt"
    over_ckpt.write_bytes(b"ckpt")
    (over_dir / "dataloader_state.json").write_text(
        json.dumps(
            {
                "epoch": 0,
                "step": loader_step,
                "producer_state": {
                    "interleave_state.json": {
                        "emitted_total": emitted_total,
                        "emitted_by_source": orig_emitted,
                        "repeats_by_source": orig_repeats,
                        "docs_consumed_by_source": orig_docs,
                        "raw_rows_by_source": orig_raw_rows,
                        "seed": 42,
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    # Case 1: batch_size=2 scales over-buffered state down to ceil(consumed * 1.25).
    cache_scaled = tmp_path / "cache_scaled"
    assert (
        StageInitLoader.seed_rolling_cache(
            over_ckpt, cache_scaled, seq_len=seq_len, batch_size=batch_size
        )
        is True
    )
    expected_tokens = math.ceil(consumed_tokens * 1.25)
    expected_scale = expected_tokens / float(emitted_total)
    scaled_il = json.loads((cache_scaled / "interleave_state.json").read_text(encoding="utf-8"))
    assert scaled_il["emitted_total"] == expected_tokens
    assert scaled_il["emitted_by_source"] == {
        k: int(round(v * expected_scale)) for k, v in orig_emitted.items()
    }
    assert scaled_il["repeats_by_source"] == {"fineweb_edu": 0, "swallow_code_v2": 0}
    assert scaled_il["docs_consumed_by_source"] == {
        k: math.ceil(v * expected_scale) for k, v in orig_docs.items()
    }
    assert scaled_il["raw_rows_by_source"] == {
        k: math.ceil(v * expected_scale) for k, v in orig_raw_rows.items()
    }

    # Case 2: 3-arg legacy call (batch_size=None) leaves over-buffered state unchanged.
    cache_legacy = tmp_path / "cache_legacy"
    assert StageInitLoader.seed_rolling_cache(over_ckpt, cache_legacy, seq_len=seq_len) is True
    legacy_il = json.loads((cache_legacy / "interleave_state.json").read_text(encoding="utf-8"))
    assert legacy_il["emitted_total"] == emitted_total
    assert legacy_il["repeats_by_source"] == orig_repeats
    assert legacy_il["docs_consumed_by_source"] == orig_docs
    assert legacy_il["raw_rows_by_source"] == orig_raw_rows

    # Case 3: non-over-buffered state (<= 2x consumed) is left untouched.
    ok_dir = tmp_path / "ok_src"
    ok_dir.mkdir()
    ok_ckpt = ok_dir / "latest.pt"
    ok_ckpt.write_bytes(b"ckpt")
    ok_total = consumed_tokens * 2
    ok_docs = {"fineweb_edu": 50_000, "swallow_code_v2": 40_000}
    (ok_dir / "dataloader_state.json").write_text(
        json.dumps(
            {
                "epoch": 0,
                "step": loader_step,
                "producer_state": {
                    "interleave_state.json": {
                        "emitted_total": ok_total,
                        "emitted_by_source": {
                            "fineweb_edu": consumed_tokens,
                            "swallow_code_v2": consumed_tokens,
                        },
                        "docs_consumed_by_source": ok_docs,
                        "seed": 42,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    cache_ok = tmp_path / "cache_ok"
    assert (
        StageInitLoader.seed_rolling_cache(
            ok_ckpt, cache_ok, seq_len=seq_len, batch_size=batch_size
        )
        is True
    )
    ok_il = json.loads((cache_ok / "interleave_state.json").read_text(encoding="utf-8"))
    assert ok_il["emitted_total"] == ok_total
    assert ok_il["docs_consumed_by_source"] == ok_docs


def test_seed_rolling_cache_preserves_consumer_accurate_and_phase1_done_across_pods(
    tmp_path: Path,
) -> None:
    """Spec 2.13 (Blocker #1): consumer_accurate=True or phase1_done=True never rewinds."""
    emitted_total = 257_800_000
    orig_emitted = {"fineweb_edu": 140_000_000, "swallow_code_v2": 117_800_000}
    orig_repeats = {"fineweb_edu": 1, "swallow_code_v2": 0}
    orig_docs = {"fineweb_edu": 160_000, "swallow_code_v2": 95_000}
    orig_raw_rows = {"fineweb_edu": 175_000, "swallow_code_v2": 110_000}
    interleave_payload = {
        "emitted_total": emitted_total,
        "emitted_by_source": orig_emitted,
        "repeats_by_source": orig_repeats,
        "docs_consumed_by_source": orig_docs,
        "raw_rows_by_source": orig_raw_rows,
        "seed": 42,
    }

    # Case 1: Pod #1 checkpoint tagged consumer_accurate=True with small local step=500.
    pod1_dir = tmp_path / "pod1_ckpt"
    pod1_dir.mkdir()
    pod1_ckpt = pod1_dir / "latest.pt"
    pod1_ckpt.write_bytes(b"ckpt")
    (pod1_dir / "dataloader_state.json").write_text(
        json.dumps(
            {
                "epoch": 0,
                "step": 500,
                "producer_state": {
                    "interleave_state.json": interleave_payload,
                    "consumer_accurate": True,
                },
            }
        ),
        encoding="utf-8",
    )
    pod2_cache = tmp_path / "pod2_cache"
    assert (
        StageInitLoader.seed_rolling_cache(pod1_ckpt, pod2_cache, seq_len=8192, batch_size=2)
        is True
    )
    seeded = json.loads((pod2_cache / "interleave_state.json").read_text(encoding="utf-8"))
    assert seeded == interleave_payload

    # Case 2: phase1_done=True skips scaling even without consumer_accurate tag.
    p1_done_dir = tmp_path / "p1_done_ckpt"
    p1_done_dir.mkdir()
    p1_done_ckpt = p1_done_dir / "latest.pt"
    p1_done_ckpt.write_bytes(b"ckpt")
    (p1_done_dir / "dataloader_state.json").write_text(
        json.dumps(
            {
                "epoch": 0,
                "step": 500,
                "producer_state": {
                    "interleave_state.json": interleave_payload,
                    "phase1_done": True,
                },
            }
        ),
        encoding="utf-8",
    )
    p2_cache = tmp_path / "p2_cache"
    assert (
        StageInitLoader.seed_rolling_cache(p1_done_ckpt, p2_cache, seq_len=8192, batch_size=2)
        is True
    )
    seeded_p2 = json.loads((p2_cache / "interleave_state.json").read_text(encoding="utf-8"))
    assert seeded_p2 == interleave_payload
    assert (p2_cache / "phase1.done").is_file()
