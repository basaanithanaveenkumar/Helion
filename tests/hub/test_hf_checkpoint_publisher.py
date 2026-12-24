"""Offline unit tests for HfCheckpointPublisher using a fake HF API."""

import json
from pathlib import Path
from typing import Any

import pytest

from helion.hub.hf_checkpoint_publisher import HfCheckpointPublisher


class _FakeHfApi:
    def __init__(self) -> None:
        self.repos: list[dict[str, Any]] = []
        self.uploads: list[dict[str, Any]] = []

    def create_repo(self, **kwargs: Any) -> None:
        self.repos.append(kwargs)

    def upload_file(self, **kwargs: Any) -> None:
        self.uploads.append(kwargs)


def test_publish_best_uploads_checkpoint_and_summary(tmp_path: Path) -> None:
    """Uploads best checkpoint and training_summary.json with effective sample size."""
    ckpt = tmp_path / "best.pt"
    ckpt.write_bytes(b"weights")
    summary = HfCheckpointPublisher.build_training_summary(
        num_samples=1000, num_batches=50, batch_size=4, grad_accum_steps=5,
        datasets=["fineweb_edu", "stackv2_edu_python"],
        mixture_weights={"english": 0.7, "code": 0.3},
        best_val_metrics={"val/loss": 2.1},
    )
    assert summary["effective_batch_size"] == 20
    assert summary["effective_total_samples"] == 1000

    api = _FakeHfApi()
    pub = HfCheckpointPublisher("org/helion-1b", private=True)
    url = pub.publish_best(ckpt, summary, api=api)
    assert url == "https://huggingface.co/org/helion-1b/tree/main/best"
    assert len(api.repos) == 1
    paths = [u["path_in_repo"] for u in api.uploads]
    assert paths == ["best/best.pt", "best/training_summary.json"]
    saved = json.loads((tmp_path / "training_summary.json").read_text(encoding="utf-8"))
    assert saved["training_mixture"] == {"english": 0.7, "code": 0.3}
    with pytest.raises(ValueError):
        HfCheckpointPublisher("invalid-repo-name")
