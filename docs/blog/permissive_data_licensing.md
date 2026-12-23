# Permissive Data Licensing, Offline Packing, and Contamination Checks

## Why
Training a language model on scraped web text or code carries real legal risk. A single repository with a copyleft license (`GPL-3.0`) or non-commercial clause (`CC-BY-NC`) can restrict how you distribute or monetize the trained weights. Worse, teams sometimes accidentally mix evaluation benchmarks into pretraining data, inflating scores without improving the model.

## What
Helion enforces commercial license compliance in code and configuration—not just in documentation—using:
- A strict policy file (`configs/data/license_policy.yaml`) loaded by `LicensePolicy`.
- Record-level filtering (`LicenseFilter`) wired into both `HfTextDataset` and `FakeTextDataset`.
- Separate YAML configs for Helion's **zero-caveat default commercial mix** (`configs/data/mixes/pretrain.yaml`) and its **two-stage benchmark mix** (`configs/data/mixes/pretrain_benchmark.yaml`).
- Offline resumable token packing (`TokenPacker`) with `uint16`/`uint32` memory-mapped shards, SHA-256 + 13-gram **MinHash-lite** deduplication (`DuplicateDetector`), and 13-gram evaluation overlap detection (`ContaminationChecker`).
- Required attribution tracking in `NOTICE.md` and mandatory agent policy rules in `AGENTS.md`.

## Ideas from Scratch

### 1. Why "Open" Does Not Always Mean "Commercial With Zero Restrictions"
Think of software and dataset licenses in three buckets:
1. **Unrestricted permissive (zero caveats):** `CC0-1.0`, Public Domain, `0BSD`, `MIT`, `Apache-2.0`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `Unlicense`, `zlib`, `PDDL`. You can train and ship commercial models without extra restrictions.
2. **Attribution-required open:** `ODC-By-1.0` (e.g., `FineWeb-Edu`, `FineMath`) and `CC-BY-4.0`. Commercial training is allowed, **provided you give attribution** (which Helion records in `NOTICE.md`). Note that web corpora derived from Common Crawl also carry Common Crawl's Terms of Use.
3. **Restricted / forbidden for training:** `CC-BY-NC*` (non-commercial), `CC-BY-SA*` (share-alike, including **ARC**—evaluation only!), `GPL*`/`AGPL*`/`LGPL*` (copyleft), empty/unknown licenses, and gated non-commercial terms.

```mermaid
flowchart LR
    D["HF / Local Record"] --> P["LicensePolicy (allowlist + denied_patterns)"]
    P --> F["LicenseFilter (per-file / per-repo licenses)"]
    F -->|Allowed| Q["DuplicateDetector + ContaminationChecker (13-gram)"]
    F -->|Denied| X["Dropped or LicenseViolationError"]
    Q --> K["TokenPacker (resumable uint16/uint32 memmap + manifest)"]
```
*Notice:* Unknown, empty, or denied-pattern licenses fail closed rather than slipping silently into a training shard.

### 2. Design Justifications
- **Per-file filtering on code corpora:** Multi-repo code datasets contain mixed licenses. `LicenseFilter` checks that a record's detected license list is non-empty and that **every** license in that list passes `LicensePolicy` (for example, `bigcode/the-stack-dedup` is registered with `enabled: false` because of its gating terms, while `common-pile/stackv2_edu_filtered` filters strictly to permissive Python code).
- **Two-stage default vs benchmark mixes:** Every mix is a declarative YAML with `stable` (87.5%) and `anneal` (12.5%) stages:

| Mix Config | Domain | Stage 1: Stable | Stage 2: Annealing | Notes |
| --- | --- | --- | --- | --- |
| `pretrain.yaml` (default) | Web (0.65 / 0.55) | `common_corpus` (0.25), `cosmopedia` (0.20), `mixturevitae` (0.20) | `common_corpus` (0.20), `cosmopedia` (0.20), `mixturevitae` (0.15) | Filtered to PD / CC0 / CC-BY / Apache-2.0 / Tier 1 |
| `pretrain.yaml` (default) | Code (0.25) | `stackv2_edu_python` (0.15), `ultradata_code` (0.10) | `stackv2_edu_python` (0.15), `ultradata_code` (0.10) | Strictly permissive + Apache-2.0 |
| `pretrain.yaml` (default) | Math (0.10 / 0.20) | `ultradata_math` (0.10) | `ultradata_math` (0.08), `numinamath_cot` (0.06), `openthoughts3` (0.06) | Apache-2.0 reasoning anneal |
| `pretrain_benchmark.yaml` | Web | `fineweb_edu` 3+ (0.70) | `fineweb_edu_4plus` (0.525) | ODC-By 1.0 (tracked in `NOTICE.md`) |
| `pretrain_benchmark.yaml` | Code | `stackv2_edu_python` (0.20) | `stackv2_edu_python` min 500 chars (0.25) | Strictly permissive Python |
| `pretrain_benchmark.yaml` | Math | `finemath_3plus` (0.10) | `finemath_4plus` (0.225) | ODC-By 1.0 (tracked in `NOTICE.md`) |

- **`uint16` offline packing + completion manifests:** With `vocab_size <= 65,536`, each token takes only 2 bytes (`uint16`) instead of 8 bytes (`int64`)—a **4× disk reduction**. Documents are separated by `<|endoftext|>`, windows store `[domain_id, num_bytes]` in `.meta.npy` for exact per-domain loss and **bits per byte (BPB)**, and `manifest.json` (`complete: true` + shard checksums) makes packing resumable and reusable across runs.
- **13-gram dedup & contamination checks:** Exact SHA-256 catches verbatim repeats, 13-gram MinHash-lite catches near-duplicates, and `ContaminationChecker` flags exact 13-gram overlaps against local evaluation files.
- **Permissive Python dependencies only:** Every library in `pyproject.toml` is `MIT`, `Apache-2.0`, `BSD`, or `PSF-2.0` (`torch`, `pydantic`, `pyyaml`, `loguru`, `tokenizers`, `datasets`, `huggingface_hub`, `tensorboard`, `numpy`, `matplotlib`, `nvidia-ml-py`).

## Limitations & Open Work
- License metadata on third-party Hugging Face repositories is only as accurate as the upstream scanner; legal review is still recommended before shipping a commercial model derived from web scrapes.
- Streaming ingestion of full multi-terabyte Hugging Face corpora has not been executed locally; all dataset configs are tested offline with mocked/local fixtures.
- `DuplicateDetector` uses an in-memory SHA-256 + 32-hash MinHash-lite design suited for moderate shards; billion-document corpora will need a distributed disk-backed dedup stage.
