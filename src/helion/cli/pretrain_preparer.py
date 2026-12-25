"""Automatically ensures tokenizer and offline packed token caches exist before pretraining."""

from pathlib import Path
from typing import Any

import yaml
from loguru import logger

from helion.data.datasets.hf_text_dataset import HfTextDataset
from helion.data.licensing.license_policy import LicensePolicy
from helion.data.preprocessing.token_packer import TokenPacker
from helion.data.tokenization.bpe_trainer import BpeTrainer
from helion.data.tokenization.helion_tokenizer import HelionTokenizer


class PretrainPreparer:
    """Reuses existing tokenizer/token caches, building only missing artifacts once."""

    def __init__(
        self,
        train_cache_dir: str | Path,
        val_cache_dir: str | Path | None = None,
        tokenizer_path: str | Path = "outputs/tokenizer_study/v65536/tokenizer.json",
        data_mix_path: str | Path = "configs/data/mixes/pretrain.yaml",
        datasets_dir: str | Path = "configs/data/datasets",
        vocab_size: int = 65536,
        seq_len: int = 1024,
        max_bytes_per_source: int = 5_000_000,
        seed: int = 42,
    ) -> None:
        """Store cache directories, tokenizer path, dataset mix, and packing parameters."""
        self.train_cache_dir = Path(train_cache_dir)
        self.val_cache_dir = Path(val_cache_dir) if val_cache_dir else None
        self.tokenizer_path = Path(tokenizer_path)
        self.data_mix_path = Path(data_mix_path)
        self.datasets_dir = Path(datasets_dir)
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.max_bytes_per_source = max_bytes_per_source
        self.seed = seed

    def _collect_records(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        mix = yaml.safe_load(self.data_mix_path.read_text(encoding="utf-8"))
        policy = LicensePolicy.from_yaml()
        val_sources = mix.get("validation", {}).get("sources", [])
        train_records: list[dict[str, Any]] = []
        val_records: list[dict[str, Any]] = []
        for entry in val_sources:
            ds_yaml = self.datasets_dir / f"{entry['dataset']}.yaml"
            if not ds_yaml.is_file():
                continue
            ds = HfTextDataset.from_yaml(
                ds_yaml, policy=policy, max_bytes=self.max_bytes_per_source
            )
            docs = list(ds)
            if not docs:
                continue
            split_idx = max(1, int(len(docs) * 0.9)) if len(docs) > 1 else 1
            train_records.extend(docs[:split_idx])
            val_records.extend(docs[split_idx:] or docs[:1])
        return train_records, val_records

    def _ensure_tokenizer(self, train_records: list[dict[str, Any]]) -> HelionTokenizer:
        if self.tokenizer_path.is_file():
            logger.info(f"Reusing existing tokenizer: {self.tokenizer_path}")
            return HelionTokenizer.load(self.tokenizer_path)
        logger.info(f"Tokenizer missing at {self.tokenizer_path}; training {self.vocab_size} BPE.")
        trainer = BpeTrainer(vocab_size=self.vocab_size, min_frequency=2)
        trainer.train([r["text"] for r in train_records], output_dir=self.tokenizer_path.parent)
        return HelionTokenizer.load(self.tokenizer_path)

    def _pack_if_missing(
        self, target: Path, records: list[dict[str, Any]], tok: HelionTokenizer, cache_key: str
    ) -> None:
        if (target / "manifest.json").is_file():
            logger.info(f"Reusing existing packed cache: {target}")
            return
        if not records:
            raise ValueError(f"No records available to pack cache '{target}'.")
        logger.info(f"Packing {len(records)} documents into {target} (seq_len={self.seq_len}).")
        packer = TokenPacker(tokenizer=tok, seq_len=self.seq_len, seed=self.seed)
        packer.pack(records, output_dir=target, cache_key=cache_key, mix_name="pretrain")

    def ensure_ready(self) -> None:
        """Ensure train (and optional val) token cache manifests exist before training starts."""
        train_ok = (self.train_cache_dir / "manifest.json").is_file()
        val_ok = self.val_cache_dir is None or (self.val_cache_dir / "manifest.json").is_file()
        if train_ok and val_ok:
            return
        train_records, val_records = self._collect_records()
        tok = self._ensure_tokenizer(train_records)
        self._pack_if_missing(self.train_cache_dir, train_records, tok, "pretrain_train")
        if self.val_cache_dir is not None:
            self._pack_if_missing(self.val_cache_dir, val_records, tok, "pretrain_val")
