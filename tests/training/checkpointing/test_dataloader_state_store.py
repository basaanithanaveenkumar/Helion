"""Dataloader sidecar state store tests."""

from pathlib import Path

from helion.training.checkpointing.dataloader_state_store import DataloaderStateStore


def test_dataloader_state_store_roundtrip_and_pointer(tmp_path: Path) -> None:
    store = DataloaderStateStore(tmp_path)
    assert store.load() is None

    loader_state = {
        "epoch": 0,
        "step": 1234,
        "producer_state": {"phase1_done": True, "interleave_state.json": {"idx": 5}},
    }
    path = store.save(latest_step=500, loader_state=loader_state)
    assert path.name == "dataloader_state.json"
    assert path.is_file()

    loaded = store.load()
    assert loaded is not None
    assert loaded["latest_checkpoint"] == "latest.pt"
    assert loaded["latest_step"] == 500
    assert loaded["loader_step"] == 1234
    assert loaded["phase"] == "phase2"

    restored = store.to_loader_state(loaded)
    assert restored == {
        "epoch": 0,
        "step": 1234,
        "producer_state": {"phase1_done": True, "interleave_state.json": {"idx": 5}},
    }


def test_dataloader_state_store_corrupt_file_returns_none(tmp_path: Path) -> None:
    store = DataloaderStateStore(tmp_path)
    store.path.write_text("{not valid json", encoding="utf-8")
    assert store.load() is None
