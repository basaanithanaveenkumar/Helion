"""Memmap-backed dataset of packed pretraining token windows."""

import bisect
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

from helion.core.registry import DATASETS


@DATASETS.register("packed_tokens")
class PackedTokenDataset(Dataset[dict[str, Tensor]]):
    """Memory-mapped reader over packed ``.bin`` and ``.meta.npy`` shards."""

    manifest: dict[str, Any]
    seq_len: int
    pad_id: int
    eos_id: int

    def __init__(self, cache_dir: str | Path) -> None:
        """Load ``manifest.json`` and open shard memmaps."""
        self.cache_dir = Path(cache_dir)
        manifest_path = self.cache_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Packed token manifest not found: {manifest_path}")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.seq_len = int(self.manifest["seq_len"])
        self.pad_id = int(self.manifest["pad_id"])
        self.eos_id = int(self.manifest["eos_id"])
        np_dtype = np.dtype(str(self.manifest["dtype"]))
        window_size = self.seq_len + 1
        self._shards: list[np.memmap[Any, Any]] = []
        self._metas: list[np.ndarray] = []
        self._offsets: list[int] = [0]
        for entry in self.manifest.get("shards", []):
            num_win = int(entry["num_windows"])
            mm = np.memmap(
                self.cache_dir / entry["bin_file"],
                dtype=np_dtype,
                mode="r",
                shape=(num_win, window_size),
            )
            meta = np.load(self.cache_dir / entry["meta_file"], mmap_mode="r")
            self._shards.append(mm)
            self._metas.append(meta)
            self._offsets.append(self._offsets[-1] + num_win)
        self._total = self._offsets[-1]

    def __len__(self) -> int:
        """Return total number of packed windows across all shards."""
        return self._total

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        """Return ``input_ids``, ``labels``, ``loss_mask``, ``domain_id``, and ``num_bytes``."""
        if index < 0:
            index += self._total
        if not 0 <= index < self._total:
            raise IndexError(f"Index {index} out of range for dataset of length {self._total}.")
        shard_idx = bisect.bisect_right(self._offsets, index) - 1
        local_idx = index - self._offsets[shard_idx]
        window = np.array(self._shards[shard_idx][local_idx], dtype=np.int64)
        meta = self._metas[shard_idx][local_idx]
        input_ids = torch.from_numpy(window[:-1].copy())  # (T,)
        labels = torch.from_numpy(window[1:].copy())  # (T,)
        loss_mask = (labels != self.pad_id).to(dtype=torch.float32)  # (T,)
        domain_id = torch.tensor(int(meta[0]), dtype=torch.long)  # ()
        num_bytes = torch.tensor(int(meta[1]), dtype=torch.long)  # ()
        return {
            "input_ids": input_ids,
            "labels": labels,
            "loss_mask": loss_mask,
            "domain_id": domain_id,
            "num_bytes": num_bytes,
        }
