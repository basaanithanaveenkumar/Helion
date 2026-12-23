"""CLI entry point ``helion-tokenizer`` for training, stage-1 studies, and packing."""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from helion.core.builder import _StrictSafeLoader
from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.data.datasets.fake_text_dataset import FakeTextDataset
from helion.data.datasets.hf_text_dataset import HfTextDataset
from helion.data.licensing.license_policy import LicensePolicy
from helion.data.preprocessing.token_packer import TokenPacker
from helion.data.tokenization.bpe_trainer import BpeTrainer
from helion.data.tokenization.helion_tokenizer import HelionTokenizer
from helion.data.tokenization.super_bpe_trainer import SuperBpeTrainer
from helion.evaluation.tokenizer.tokenizer_comparison import TokenizerComparison
from helion.logging_utils.exception_handler import ExceptionHandler


def _load_yaml(path: str | Path) -> dict[str, Any]:
    yaml_path = Path(path)
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Tokenizer config not found: {yaml_path}")
    data = yaml.load(yaml_path.read_text(encoding="utf-8"), Loader=_StrictSafeLoader)
    if not isinstance(data, dict):
        raise ConfigSchemaError(f"Tokenizer config {yaml_path} must be a YAML mapping.")
    return data


def _read_texts(cfg: dict[str, Any]) -> list[str]:
    if isinstance(cfg.get("texts"), list):
        return [str(t) for t in cfg["texts"]]
    if cfg.get("input_file"):
        return [
            line for line in Path(cfg["input_file"]).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    raise ConfigSchemaError("Config must provide 'texts' list or 'input_file' path.")


def _split_disjoint(texts: list[str], held_out_fraction: float) -> tuple[list[str], list[str]]:
    if len(texts) < 2:
        return list(texts), []
    n_hold = max(1, int(round(len(texts) * held_out_fraction)))
    n_hold = min(n_hold, len(texts) - 1)
    return texts[:-n_hold], texts[-n_hold:]


def _load_domain_datasets(cfg: dict[str, Any]) -> tuple[list[str], dict[str, list[str]]]:
    datasets_cfg = cfg["datasets"]
    max_bytes = int(cfg.get("max_bytes_per_domain", 5_000_000))
    hold_frac = float(cfg.get("held_out_fraction", 0.1))
    policy = LicensePolicy.from_yaml()
    train_texts: list[str] = []
    held_out: dict[str, list[str]] = {}
    for domain, ds_ref in datasets_cfg.items():
        ref_path = Path(str(ds_ref))
        if ref_path.suffix.lower() in (".yaml", ".yml"):
            ds: Any = HfTextDataset.from_yaml(ref_path, policy=policy, max_bytes=max_bytes)
        else:
            ds = FakeTextDataset(
                name=str(domain), path=ref_path, domain=str(domain),
                policy=policy, max_bytes=max_bytes,
            )
        domain_texts = [rec["text"] for rec in ds]
        tr, ho = _split_disjoint(domain_texts, hold_frac)
        train_texts.extend(tr)
        held_out[str(domain)] = ho
    return train_texts, held_out


def _run_train(cfg: dict[str, Any]) -> int:
    tok_type = str(cfg.get("tokenizer_type", "bpe"))
    vocab_size = int(cfg.get("vocab_size", 65536))
    min_freq = int(cfg.get("min_frequency", 2))
    out_dir = Path(cfg["output_dir"])
    texts = _read_texts(cfg)
    trainer: Any = (
        SuperBpeTrainer(vocab_size=vocab_size, min_frequency=min_freq)
        if tok_type == "super_bpe"
        else BpeTrainer(vocab_size=vocab_size, min_frequency=min_freq)
    )
    trainer.train(texts, output_dir=out_dir)
    return 0


def _run_study(cfg: dict[str, Any]) -> int:
    if isinstance(cfg.get("datasets"), dict) and "texts" not in cfg and "input_file" not in cfg:
        train_texts, held_out = _load_domain_datasets(cfg)
    else:
        raw_texts = _read_texts(cfg)
        if isinstance(cfg.get("held_out_by_domain"), dict):
            train_texts = raw_texts
            held_out = {str(k): [str(x) for x in v] for k, v in cfg["held_out_by_domain"].items()}
        else:
            if len(raw_texts) < 2:
                raise ConfigSchemaError(
                    "Tokenizer study requires at least 2 texts to split train and held-out "
                    "disjointly."
                )
            hold_frac = float(cfg.get("held_out_fraction", 0.1))
            train_texts, ho_texts = _split_disjoint(raw_texts, hold_frac)
            held_out = {"english": ho_texts}
    comp = TokenizerComparison(
        vocab_sizes=[int(v) for v in cfg.get("vocab_sizes", [16384, 32768, 65536, 131072])],
        tokenizer_type=str(cfg.get("tokenizer_type", "bpe")),
        seed=int(cfg.get("seed", 42)),
        min_frequency=int(cfg.get("min_frequency", 2)),
        rare_threshold=int(cfg.get("rare_threshold", 5)),
        min_gain=float(cfg.get("min_gain", 0.02)),
        target_model_dim=int(cfg.get("target_model_dim", 2048)),
        target_total_params=int(cfg.get("target_total_params", 1_000_000_000)),
        tie_embeddings=bool(cfg.get("tie_embeddings", False)),
    )
    comp.run(train_texts, held_out, output_dir=Path(cfg["output_dir"]))
    return 0


def _read_records(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    if isinstance(cfg.get("records"), list):
        return list(cfg["records"])
    input_file = cfg.get("input_file")
    if input_file and str(input_file).lower().endswith(".jsonl"):
        out: list[dict[str, Any]] = []
        for line in Path(input_file).read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                out.append({"text": str(rec["text"]), "domain": str(rec.get("domain", "english"))})
        return out
    texts = _read_texts(cfg)
    return [{"text": t, "domain": str(cfg.get("domain", "english"))} for t in texts]


def _run_pack(cfg: dict[str, Any]) -> int:
    tok_path = Path(cfg["tokenizer_path"]) if "tokenizer_path" in cfg else (
        Path(cfg["tokenizer_dir"]) / "tokenizer.json"
    )
    tok = HelionTokenizer.load(tok_path)
    records = _read_records(cfg)
    packer = TokenPacker(
        tokenizer=tok, seq_len=int(cfg.get("seq_len", 256)), seed=int(cfg.get("seed", 42))
    )
    packer.pack(
        records, output_dir=Path(cfg["output_dir"]),
        cache_key=str(cfg.get("cache_key", "default")),
        mix_name=str(cfg.get("mix_name", "default")),
    )
    return 0


def _run_cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="helion-tokenizer", description="Helion tokenizer CLI.")
    sub = parser.add_subparsers(dest="command", required=True)
    for cmd in ("train", "study", "pack"):
        p = sub.add_parser(cmd)
        p.add_argument("--config", required=True, help=f"YAML config for tokenizer {cmd}.")
    args = parser.parse_args(argv)
    cfg = _load_yaml(args.config)
    if args.command == "train":
        return _run_train(cfg)
    if args.command == "study":
        return _run_study(cfg)
    return _run_pack(cfg)


def main(argv: Sequence[str] | None = None) -> int:
    """Run ``train``, ``study``, or ``pack`` tokenizer workflows from YAML config."""
    return ExceptionHandler.run(lambda: _run_cli(argv), context="helion-tokenizer")


if __name__ == "__main__":
    raise SystemExit(main())
