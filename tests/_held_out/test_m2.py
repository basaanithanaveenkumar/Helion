"""Held-out end-to-end integration and behaviour audits for Milestone M2."""

import json
import os
from pathlib import Path

import torch

from helion.data.datasets.fake_text_dataset import FakeTextDataset
from helion.data.datasets.packed_token_dataset import PackedTokenDataset
from helion.data.loaders.pretrain_loader import PretrainLoader
from helion.data.mixing.mixture_sampler import MixtureSampler
from helion.data.preprocessing.token_packer import TokenPacker
from helion.data.quality.contamination_checker import ContaminationChecker
from helion.data.quality.duplicate_detector import DuplicateDetector
from helion.data.tokenization.bpe_trainer import BpeTrainer


def _long_passage(prefix: str, suffix: str = "end", words: int = 45) -> str:
    """Construct a multi-word passage for deterministic 13-gram dedup and leak checks."""
    core = " ".join(f"{prefix}_term_{idx:02d}" for idx in range(words - 1))
    return f"{core} {suffix}"


def test_held_out_packer_resumability_dtypes_eos_and_quality_rates(tmp_path: Path) -> None:
    """Spec §4 & §5 (M2 Audit): verifies cache reuse, uint16/uint32, EOS, and quality rates."""
    bench_leak = _long_passage("eval_benchmark_gsm", suffix="q1", words=24)
    eval_file = tmp_path / "eval_bench.jsonl"
    eval_file.write_text(json.dumps({"text": bench_leak}) + "\n", encoding="utf-8")

    doc_clean = _long_passage("unique_science_doc", suffix="v1", words=45)
    doc_near = _long_passage("unique_science_doc", suffix="v2", words=45)
    doc_code = "def step_fn(x, y):\n    return x * 2 + y\n" * 4
    doc_leaked = f"Training wrapper around leaked prompt: {bench_leak} conclusion."

    tok_u16, _ = BpeTrainer(vocab_size=600, min_frequency=2, seed=42).train(
        [doc_clean, doc_code, doc_leaked]
    )
    records = [
        {"text": doc_clean, "domain": "english", "source": "web", "num_bytes": len(doc_clean)},
        {"text": doc_clean, "domain": "english", "source": "web", "num_bytes": len(doc_clean)},
        {"text": doc_near, "domain": "english", "source": "web", "num_bytes": len(doc_near)},
        {"text": doc_code, "domain": "code", "source": "code", "num_bytes": len(doc_code)},
        {"text": doc_leaked, "domain": "math", "source": "math", "num_bytes": len(doc_leaked)},
    ]

    dedup = DuplicateDetector(ngram_size=13, num_hashes=64, jaccard_threshold=0.8, seed=42)
    contam = ContaminationChecker.from_files([eval_file], ngram_size=13)
    packer = TokenPacker(tokenizer=tok_u16, seq_len=16, shard_windows=4, seed=42)

    manifest = packer.pack(
        records,
        output_dir=tmp_path,
        cache_key="m2_u16",
        mix_name="audit_mix",
        duplicate_detector=dedup,
        contamination_checker=contam,
    )
    assert manifest["complete"] is True
    assert manifest["dtype"] == "uint16"
    assert set(manifest["per_domain_bytes"].keys()) >= {"english", "code", "math"}
    assert manifest["duplicate_rate"] > 0.0
    assert manifest["contamination_rate"] > 0.0

    # Resumability check: backdated shard mtimes must remain untouched on second pack call.
    cache_u16 = tmp_path / "m2_u16"
    shards = sorted([*cache_u16.glob("*.bin"), *cache_u16.glob("*.meta.npy")])
    assert len(shards) >= 2
    old_mtime = 1_680_000_000.0
    for fpath in shards:
        os.utime(fpath, (old_mtime, old_mtime))

    reused = packer.pack(records, output_dir=tmp_path, cache_key="m2_u16", mix_name="audit_mix")
    assert reused == manifest
    for fpath in shards:
        assert abs(fpath.stat().st_mtime - old_mtime) < 1.0

    # uint32 check for vocab_size > 65536.
    tok_u32, _ = BpeTrainer(vocab_size=65600, min_frequency=2, seed=42).train(["ab ab cd cd"])
    packer_u32 = TokenPacker(tokenizer=tok_u32, seq_len=8, shard_windows=4, seed=42)
    man_u32 = packer_u32.pack(
        [{"text": "ab cd ab cd", "domain": "english", "source": "s", "num_bytes": 11}],
        output_dir=tmp_path,
        cache_key="m2_u32",
    )
    assert man_u32["dtype"] == "uint32"


def test_held_out_end_to_end_mixer_to_packer_to_memmap_and_resumable_loader(
    tmp_path: Path,
) -> None:
    """Spec §4 & §5 (M2 Pipeline): FakeTextDataset -> Mixer -> Packer -> Loader resume."""
    eng_path = tmp_path / "eng.jsonl"
    code_path = tmp_path / "code.jsonl"
    eng_rows = [{"text": f"English article {i} with multi word content."} for i in range(25)]
    code_rows = [{"text": f"def fn_{i}(x):\n    return x + {i}"} for i in range(25)]
    eng_path.write_text("\n".join(json.dumps(r) for r in eng_rows) + "\n", encoding="utf-8")
    code_path.write_text("\n".join(json.dumps(r) for r in code_rows) + "\n", encoding="utf-8")

    ds_eng = FakeTextDataset(name="eng", path=eng_path, domain="english", license="mit")
    ds_code = FakeTextDataset(name="code", path=code_path, domain="code", license="apache-2.0")

    train_texts = [r["text"] for r in eng_rows] + [r["text"] for r in code_rows]
    tok, _ = BpeTrainer(vocab_size=576, min_frequency=2, seed=42).train(train_texts)

    mixer = MixtureSampler(
        stable_sources=[("eng", ds_eng, 0.6), ("code", ds_code, 0.4)],
        total_records=30,
        seed=42,
    )
    packer = TokenPacker(tokenizer=tok, seq_len=16, shard_windows=4, seed=42)
    packer.pack(mixer, output_dir=tmp_path, cache_key="e2e_pack", mix_name="e2e")

    packed_ds = PackedTokenDataset(tmp_path / "e2e_pack")
    assert len(packed_ds) >= 6

    # Verify EOS is never masked (1.0) while PAD is masked (0.0), and labels shift input_ids.
    for idx in range(len(packed_ds)):
        sample = packed_ds[idx]
        assert torch.equal(sample["input_ids"][1:], sample["labels"][:-1])
        eos_locs = sample["labels"] == packed_ds.eos_id
        pad_locs = sample["labels"] == packed_ds.pad_id
        if eos_locs.any():
            assert torch.all(sample["loss_mask"][eos_locs] == 1.0)
        if pad_locs.any():
            assert torch.all(sample["loss_mask"][pad_locs] == 0.0)

    # Full-epoch reference vs mid-epoch state_dict checkpoint resume.
    full_loader = PretrainLoader(packed_ds, batch_size=2, seed=314, shuffle=True, drop_last=True)
    full_batches = list(full_loader)
    assert len(full_batches) >= 3

    interrupted = PretrainLoader(packed_ds, batch_size=2, seed=314, shuffle=True, drop_last=True)
    it = iter(interrupted)
    first_batch = next(it)
    assert torch.equal(first_batch["input_ids"], full_batches[0]["input_ids"])
    saved_cursor = interrupted.state_dict()

    resumed = PretrainLoader(packed_ds, batch_size=2, seed=314, shuffle=True, drop_last=True)
    resumed.load_state_dict(saved_cursor)
    rest = list(resumed)
    assert len(rest) == len(full_batches) - 1
    for got, expected in zip(rest, full_batches[1:], strict=True):
        assert torch.equal(got["input_ids"], expected["input_ids"])
        assert torch.equal(got["labels"], expected["labels"])
        assert torch.equal(got["loss_mask"], expected["loss_mask"])

    assert resumed.last_wait_seconds >= 0.0
    assert resumed.total_wait_seconds >= 0.0

    # Distributed world_size=2 disjoint coverage over the packed dataset.
    rank0 = PretrainLoader(packed_ds, batch_size=1, seed=55, rank=0, world_size=2)
    rank1 = PretrainLoader(packed_ds, batch_size=1, seed=55, rank=1, world_size=2)
    r0_rows = {tuple(b["input_ids"][0].tolist()) for b in rank0}
    r1_rows = {tuple(b["input_ids"][0].tolist()) for b in rank1}
    assert len(rank0) == len(rank1)
    assert r0_rows.isdisjoint(r1_rows)


def test_held_out_dedup_and_contamination_accuracy() -> None:
    """Spec §5 (Quality Audit): exact + MinHash near-dup and 13-gram contamination rates."""
    det = DuplicateDetector(ngram_size=13, num_hashes=64, jaccard_threshold=0.8, seed=9)
    p1 = _long_passage("quantum_mechanics_lecture", suffix="part_a", words=48)
    p1_near = _long_passage("quantum_mechanics_lecture", suffix="part_b", words=48)
    p2 = _long_passage("compiler_register_allocation", suffix="part_a", words=48)

    assert det.check(p1)["is_duplicate"] is False
    assert det.check(p1)["is_exact_duplicate"] is True
    assert det.check(p1_near)["is_near_duplicate"] is True
    assert det.check(p2)["is_duplicate"] is False
    det_stats = det.summary()
    assert det_stats["total"] == 4
    assert det_stats["exact_duplicates"] == 1
    assert det_stats["near_duplicates"] == 1
    assert abs(det_stats["duplicate_rate"] - 0.5) <= 1e-6

    eval_prompt = _long_passage("held_out_eval_question", suffix="ans42", words=24)
    checker = ContaminationChecker(eval_texts=[eval_prompt], ngram_size=13)
    assert checker.check(p1) is False
    assert checker.check(f" scraped web page containing {eval_prompt} verbatim ") is True
    c_stats = checker.summary()
    assert c_stats["total"] == 2
    assert c_stats["contaminated"] == 1
    assert abs(c_stats["contamination_rate"] - 0.5) <= 1e-6
