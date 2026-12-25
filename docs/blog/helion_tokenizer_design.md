# Designing & Freezing Helion's 64k Byte-Level Tekken Tokenizer

## Why
A Large Language Model (LLM) never reads raw text directly—it reads integer token IDs produced by a **tokenizer**. Once pretraining starts, that vocabulary is locked: changing it later means re-tokenizing every dataset and usually retraining the model from scratch.

Our earlier simple regex tokenizer split Python code poorly (`3.04` bytes/token) and spent vocabulary slots inefficiently. Before committing compute to our 1B–8B model family, we wanted a single, lossless, commercial-safe `65,536`-token vocabulary tuned for **English prose, Python code, and mathematics**.

## What
We switched Helion's pre-tokenizer to the **Mistral Tekken pattern** (`Byte-Level BPE`, Byte-Pair Encoding, zero `<|unk|>` token, no NFKC normalization), trained it on **15 GB** of cleaned stratified data (**5 GB** `fineweb_edu` English + **5 GB** `stackv2_edu_python` Python + **5 GB** `finemath_3plus` Math, `min_frequency=50`), verified lossless round-trips and tail quality, and froze the result in `outputs/tokenizer_final/`.

**Headline measured result (on 150 MB held-out data, 50 MB per domain):**
- **English:** `4.5095` → **`4.7056` bytes/token** (**+4.35%**)
- **Python Code:** `3.0357` → **`3.9789` bytes/token** (**+31.07%**)
- **Math:** `3.2861` → **`3.5693` bytes/token** (**+8.62%**)
- **Overall:** **`4.0335` bytes/token**, **`65,043 / 65,280` (99.64%)** regular slots used, **`0` unfilled slots**, **`7/7`** lossless round-trip & prompt-injection checks passed.

## How
1. **Stream & clean once to disk:** Pull 5 GB each from `fineweb_edu`, `stackv2_edu_python` (Python shards `0074..0082` via streaming JSONL fallback), and `finemath_3plus`. Cap every document at **8 KB**, drop lines with **>200 consecutive non-whitespace characters**, and split out **50 MB/domain** held-out data (`100`th-doc stride).
2. **Train in Rust without Python buffering:** Call Hugging Face `tokenizers`' `backend.train(files=...)` with `TEKKEN_PATTERN`, `ByteLevel(add_prefix_space=False, use_regex=False)`, `normalizer=None`, `vocab_size=65280`, `min_frequency=50`.
3. **Append the contiguous special block:** Attach the 256 special/reserved slots at `65,280..65,535` with `lstrip=rstrip=normalized=False` and `special=True`.
4. **Verify & freeze:** Measure held-out bytes/token, single-threaded encode throughput, unused regular slots (`99.64%` used), tail tokens (`65,080..65,279`), and 7 lossless round-trip + prompt-injection checks. Pin `TEKKEN_PATTERN`, `data_hash`, `min_frequency`, and `seed` in `outputs/tokenizer_final/manifest.json`.
5. **Reuse automatically:** `PretrainPreparer` loads `outputs/tokenizer_final/tokenizer.json` directly so pretraining never retrains or drifts.

---

## Building the Idea From Scratch
Imagine compressing a Python function into numbered dictionary entries:

```text
Input:  "camelCase HTTPServer 2026"
Step 1: Regex pre-tokenizer splits text into safe chunks:
        ['camel', 'Case', ' HTTPServer', ' ', '2', '0', '2', '6']
Step 2: Byte-Level mapping converts every UTF-8 byte into an alphabet of 256 base symbols.
Step 3: BPE greedily merges the most frequent adjacent pairs up to 65,280 regular tokens.
Step 4: Special/reserved tokens sit in one contiguous block at the tail (65,280..65,535).
```

```mermaid
flowchart LR
    A["Raw Text (UTF-8)"] --> B["No Normalizer (no NFKC)"]
    B --> C["Tekken Split Regex"]
    C --> D["ByteLevel (add_prefix_space=False, use_regex=False)"]
    D --> E["BPE Merges (0..65,279)"]
    E --> F["Special/Reserved Block (65,280..65,535)"]
```

## Core Design Principles (Checklist)
- **Lossless:** `decode(encode(x))` returns exact `x` across Unicode, math, Indic/CJK, emoji, code indentation, and control bytes.
- **Representative:** Balanced `5 GB / 5 GB / 5 GB` English, Python, and Math sample matching our pretraining domains.
- **Efficient, not bloated:** `65,536` gives high compression across 1B–8B without wasting 33–54% of smaller models on embeddings.
- **No silent normalization:** Explicitly `normalizer: null` (never NFKC).
- **Safe special tokens:** 256 contiguous tail slots (`id >= 65280`), user text never encodes into them, `lstrip=rstrip=normalized=False`.
- **Clean input hygiene:** 8 KB doc cap, >200-char non-whitespace junk line filter, `min_frequency=50`.
- **Reproducible & frozen early:** `TEKKEN_PATTERN`, `data_hash`, `min_frequency`, and `seed` pinned in `manifest.json`.
- **Hardware-aligned:** `65,536` is an exact multiple of 64, 128, and 512 for tensor-core efficiency.

## Key Design Decisions & Why

| Decision | Choice | Why |
| :--- | :--- | :--- |
| **Algorithm** | Byte-Level BPE (`BpeTrainer`) | Lossless over any UTF-8 byte sequence; zero `<|unk|>` token. |
| **Vocab size** | `65,536` (`65,280` regular + `256` special) | Exact multiple of 128/512 for tensor-core efficiency; fits `uint16` caches; balances 2B–8B embedding overhead (16.8% untied at 2B, 6.7% at 8B; 8.4% tied at 2B). |
| **Pre-tokenizer** | Stock Mistral Tekken (`TEKKEN_PATTERN`) | Single-digit `\p{N}` frees ~1,500–2,000 merge slots vs `\p{N}{1,3}` and improves arithmetic consistency; splits `camelCase`; keeps combining marks `\p{M}` attached; drops English contractions so Python `'s'`/`'d'` literals aren't skewed. |
| **Whitespace** | `\s*[\r\n]+|\s+(?!\S)|\s+` | Keeps leading spaces before the final space intact so indented Python keywords share the same leading-space token as inline code. |
| **Normalization** | `None` (explicitly no NFKC) | Preserves exact bytes, math symbols, and formatting so `decode(encode(x)) == x`. |
| **Special tokens** | 256 contiguous tail slots (`65,280..65,535`) | Fast range check `id >= 65280` blocks prompt injection; `lstrip=rstrip=normalized=False` prevents eating Python indentation. |
| **Corpus & hygiene** | 5 GB/domain (15 GB total), 8 KB cap, >200-char line filter, `min_frequency=50` | Keeps high-value domain words in the tail while preventing base64/minified blobs from hijacking merge slots. |
| **Reproducibility** | Pin `TEKKEN_PATTERN`, `data_hash`, `min_frequency`, `seed` in `manifest.json` | Ensures training, evaluation, and serving always use the identical tokenizer definition. |

## Measured Benchmark Progression (All at `V = 65,536`)

| Run | Corpus | English (B/tok) | Code (B/tok) | Math (B/tok) | Overall (B/tok) | Regular Used |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Old Regex | 100 MB (Stage 1) | `4.5095` | `3.0357` | `3.2861` | `3.5093` | — |
| Pure Tekken | 100 MB (50/30/20, `min_freq=5`) | `4.6904` | `3.9577` | `3.5428` | — | — |
| **Pure Tekken (Frozen)** | **15 GB (5 GB × 3, `min_freq=50`)** | **`4.7056`** | **`3.9789`** | **`3.5693`** | **`4.0335`** | **`65,043 / 65,280` (99.64%)** |

Encode throughput on the single-threaded Python line loop measured **`3.9 MB/s` (English)**, **`2.7 MB/s` (Code)**, **`3.0 MB/s` (Math)**, and **`3.1 MB/s` overall**.

### Stage 1 Vocabulary Size Check (Why We Locked 64k)
Measured earlier on English + Python + Math before switching to Tekken:

| Vocab Size | Overall B/tok | Gain vs Prev | Rare Fraction | Untied Embed Overhead (1B) |
| ---: | ---: | ---: | ---: | ---: |
| `16,384` | `3.2138` | — | `0.49%` | `6.71%` |
| `32,768` | `3.3911` | `+5.52%` | `0.72%` | `13.42%` |
| **`65,536`** | **`3.5093`** | **`+3.49%`** | **`1.77%`** | **`26.84%`** |
| `131,072` | `3.5803` | `+2.02%` | `5.49%` | `53.69%` |

### Tail Inspection (Tokens `65,080..65,279`)
At `15 GB` with `min_frequency=50`, the final regular tokens are clean domain entries rather than hashes or base64 junk:
- Math/LaTeX: `\displaystyle`, `Ġ\}$`, `Monte`, `Coverage`, `Composition`
- Code/Systems: `Ġbfs`, `Ġenums`, `.configs`, `.servers`, `controllers`, `_ADD`, `_SPEC`, `_trig`
- Prose/Science: `Ġflavonoids`, `ĠMonterey`, `Ġpodcasts`, `Ġattainable`, `Ġcivilized`, `Ġpurposeful`

## Separate Commands (Tokenizer Never Trains Inside Pretraining)
`PretrainPreparer` **only loads** the frozen tokenizer (`outputs/tokenizer_final/tokenizer.json`) and raises `FileNotFoundError` if it is missing. Run these steps separately:

```bash
# 1. Train a single 64k Byte-Level Tekken tokenizer
uv run helion-tokenizer train --config configs/tokenizer/train.yaml

# 2. Optional Stage 1 comparison study (16k / 32k / 64k / 128k)
uv run helion-tokenizer study --config configs/tokenizer/stage1_study.yaml

# 3. Pack offline memmap token shards using the frozen tokenizer
uv run helion-tokenizer pack --config configs/tokenizer/pack.yaml

# 4. Run pretraining (reuses outputs/tokenizer_final/tokenizer.json automatically)
uv run helion-train --config configs/training/pretrain/config.yaml
```

## Baseline Comparison vs. Qwen2.5 (2.3× Larger Vocab)
Measured on the identical first `2 MB`/domain of held-out `fineweb_edu`, `stackv2_edu_python`, and `finemath_3plus`:

| Domain | Helion Pure Tekken (`65,536`) | Qwen2.5 (`151,665`) | Diff |
| :--- | ---: | ---: | ---: |
| **English** | **`4.7028` B/tok** | `4.7197` B/tok | `-0.36%` |
| **Python Code** | **`3.9101` B/tok** | `4.0270` B/tok | `-2.90%` |
| **Math** | **`3.5081` B/tok** | `3.5292` B/tok | `-0.60%` |

At **43% of Qwen2.5's vocabulary size**, Helion Pure Tekken 64k is virtually tied on English and Math.

## Non-English Leakage Audit (`0..65,279`)
Scanning decoded regular tokens in `outputs/tokenizer_final/tokenizer.json` caught **`1,433` non-English tokens (2.20% of the regular vocab)**:

| Script | Count | Action |
| :--- | ---: | :--- |
| CJK (Han/Kana/Hangul) | `1,057` | Filter non-English docs/comments before retraining |
| Cyrillic | `276` | Filter non-English docs/comments before retraining |
| Arabic | `45` | Filter non-English docs/comments before retraining |
| Devanagari | `55` | Filter non-English docs/comments before retraining |
| **Greek / Math** | **`90`** | **KEEP** (needed for math/science; never ASCII-only!) |

## 60 GB Benchmark Results (Completed — Held-Out Evaluation)
Both 60 GB tokenizers (`20 GB` English + `20 GB` Python Code + `20 GB` Math) finished training cleanly (`TOKENIZERS_PARALLELISM=true`), reaching `65,280 / 65,280` regular tokens (`65,536 / 65,536` total, `unfilled=0`, `reached_target=True`):

| Tokenizer | Corpus | Train Time | Regular / Total | `last5` Tokens |
| :--- | ---: | ---: | :---: | :--- |
| **`tekken_64k_60gb`** (`min_freq=100`) | `60 GB` | `8,777.1s` (~2h 26m) | `65,280 / 65,536` | `['.Document', 'finger', 'osomal', '-correlation', 'Ġconservationists']` |
| **`super_bpe_64k_60gb`** (`60,280` S1 + `5,000` S2) | `60 GB` | `10,547.1s` (~2h 56m) | `65,280 / 65,536` | `['ĠofĠenergy', 'ĠtoĠopen', 'ĠtoĠchoose', 'ĠtoĠmaintain', 'Ġ=Ġmap']` |

### Held-Out Compression Comparison (`50 MB` per domain, `data/cache/tokenizer_corpus/held_out/`)

| Tokenizer | Corpus | Vocab | Held-Out Used | **English B/tok** | **Code B/tok** | **Math B/tok** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`super_bpe_64k_60gb`** | `60 GB` | `65,536` | `64,209` (`97.98%`) | **`5.4332`** | **`4.2696`** | **`3.9534`** |
| `tekken_64k_15gb_final` (frozen) | `15 GB` | `65,536` | `65,044` (`99.25%`) | `4.7008` | `3.9182` | `3.5081` |
| `tekken_64k_60gb` | `60 GB` | `65,536` | `65,027` (`99.22%`) | `4.7010` | `2.6429` | `3.4890` |

**Token counts on the same 50 MB held-out files:**
- **`super_bpe_64k_60gb`:** `9,203,275` EN (`22.45s`) | `11,711,926` Code (`25.58s`) | `12,648,369` Math (`24.62s`)
- **`tekken_64k_15gb_final`:** `10,637,032` EN (`26.03s`) | `12,762,394` Code (`26.86s`) | `14,253,677` Math (`27.92s`)
- **`tekken_64k_60gb`:** `10,636,584` EN (`25.85s`) | `18,920,778` Code (`30.00s`) | `14,331,838` Math (`30.53s`)

### What Worked & What Needs Investigation
- **`super_bpe_64k_60gb` wins across all 3 domains** vs. the frozen 15 GB Pure Tekken baseline: **`+15.6%`** English B/tok, **`+9.0%`** Code B/tok, and **`+12.7%`** Math B/tok (saving `4.09M` total tokens on `150 MB` of held-out text!).
- **Open regression to investigate:** `tekken_64k_60gb` matched 15 GB Tekken on English (`4.7010` vs `4.7008`) and Math (`3.4890` vs `3.5081`) **but regressed sharply on Code (`2.6429` vs `3.9182`)**. Do **not** promote `tekken_64k_60gb` to `outputs/tokenizer_final/` before inspecting its pre-tokenizer/code merges.
- **Still open:** GPU proxy bits-per-byte (BPB) evaluation on `super_bpe_64k_60gb` vs `tekken_64k_15gb_final` (~51M `HelionLM` on RTX 3060) has not been run yet — **compression alone does not prove lower downstream BPB**, so run the GPU proxy test before replacing the frozen tokenizer.
- Saved artifacts: `outputs/tokenizer_compare_60gb/tokenizer_eval_report.json` (plus `tekken_64k/` and `super_bpe_64k/`).

## Honest Limits & Open Work
- **SuperBPE A/B not yet finished:** Our pure-Python Stage 2 `MergeContinuation` trainer ran for 25+ minutes on 60 MB before a server restart stopped it. Pure Tekken is frozen as the low-risk production default; a fast Rust/C++ Stage 2 A/B test (`60,280 Tekken + 5,000 SuperBPE`) remains open.
- **Why 15 GB (5 GB/domain) instead of 5B tokens/domain (~75–80 GB):** At `V = 65,536`, BPE merge tables saturate well before 75 GB (especially compared to 128k–256k vocabularies). Streaming 75–80 GB adds hours and RAM risk with negligible compression gain at 64k.
- **Deduplication & downstream check:** Exact 8 KB prefix slicing and >200-char non-whitespace filtering were applied, and `DuplicateDetector` runs during token packing, but MinHash dedup was not run on the raw 15 GB tokenizer slice. Final downstream bits-per-byte comparison on a proxy GPU model is still pending.
- **Git tracking:** The trained `tokenizer.json` is `4.5 MB` and can be versioned in Git or published to Hugging Face Hub; the 14 GB raw text cache under `data/cache/tokenizer_corpus/` stays gitignored.
