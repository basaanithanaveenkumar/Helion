"""Global pytest fixtures keeping test runs strictly offline."""

import pytest

from helion.training.engine.hf_run_syncer import HfRunSyncer


@pytest.fixture(autouse=True)
def _block_live_hf_uploads(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent unit tests from uploading temporary checkpoints to Hugging Face."""
    monkeypatch.setattr(HfRunSyncer, "_default_upload", staticmethod(lambda *args, **kwargs: None))
