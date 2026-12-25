# Benchmarking Helion's 60 GB SuperBPE-64k Tokenizer

## Why

A language model only sees token IDs, never raw text. If a tokenizer breaks common words, Python indentation, or LaTeX formulas into too many tiny pieces, the model spends more of its fixed context window and compute just reading the same text.

Our earlier 15 GB byte-level Tekken baseline (`tekken_64k_15gb_final`) worked well across English, code, and math, but it was trained on only 5 GB per domain (15 GB total) and used standard single-stage Byte-Pair Encoding (BPE) that never merges across whitespace boundaries. We wanted to test whether scaling the training corpus 4× (60 GB total: 20 GB × 3 domains) and switching to two-stage **SuperBPE** improves compression without wasting vocabulary slots.

## What

We trained two 65,536-token tokenizers on **60 GB** of balanced text (20 GB English, 20 GB Code, 20 GB Math), reserving **256 tail slots (`65280`–`65535`) for special tokens** (`<|endoftext|>`, `<|pad|>`, Fill-in-the-Middle sentinels, chat tags, `<think>` / `</think>`, tool calls, and reserved slots) and **65,280 slots for learned regular tokens**.

On a held-out evaluation of **50 MB per domain**, **`super_bpe_64k_60gb`** beat both the 15 GB baseline and the 60 GB Tekken run on every domain:

- **English:** `5.4332` B/tok (**+15.6%** over 15 GB baseline)
- **Code:** `4.2696` B/tok (**+9.0%** over 15 GB baseline)
- **Math:** `3.9534` B/tok (**+12.7%** over 15 GB baseline)

We froze `super_bpe_64k_60gb` under [artifacts/tokenizer/super_bpe_64k/](file:///home/ha/Music/test/Helion/artifacts/tokenizer/super_bpe_64k/) (4.5 MB `tokenizer.json`, SHA-256 verified in `SHA256SUMS`) and promoted it to the default tokenizer across all tracked pretraining configs.

---

## How SuperBPE Works (From Scratch)

Think of BPE like building a phrasebook for reading faster:

1. **Stage 1 (Standard BPE — `60,280` learned tokens):** Splits text at word and punctuation boundaries using the Mistral Tekken regex, then repeatedly merges the most frequent adjacent byte pairs. Example: `"i"`, `"n"`, `"t"` merges into `"int"`, and `"def"` becomes one token.
2. **Stage 2 (SuperBPE — `+5,000` cross-whitespace merges):** Drops the whitespace split rule (keeping only digit and newline splits `\p{N}|\r?\n`) and continues merging on a `45 MB` sample (`588,674` unique sequences). Frequent multi-word phrases like `"of the "` or `"return None"` become single tokens.

```mermaid
flowchart LR
    A["60 GB Corpus<br/>20 GB EN + 20 GB Code + 20 GB Math"] --> B["Stage 1: Tekken Regex BPE<br/>60,280 regular tokens"]
    B --> C["Stage 2: Cross-Whitespace SuperBPE<br/>+5,000 merges (min_freq=20)"]
    C --> D["65,280 Regular Tokens<br/>+ 256 Special Tokens (65280-65535)"]
    D --> E["Frozen Artifact<br/>artifacts/tokenizer/super_bpe_64k/"]
```

*What to notice:* Stage 1 fills `60,280` slots under strict word boundaries (`min_frequency=100`); Stage 2 spends the final `5,000` slots on cross-boundary phrases (`min_frequency=20`), reaching `65,280 / 65,280` with `0` unfilled slots.

---

## Measured Held-Out Results (`50 MB` per domain)

All numbers come from `outputs/tokenizer_compare_60gb/tokenizer_eval_report.json`:

| Tokenizer | Vocab Used (Held-Out) | English (B/tok) | Code (B/tok) | Math (B/tok) | EN / Code / Math Tokens |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`super_bpe_64k_60gb`** | 64,209 / 65,536 (97.98%) | **5.4332** | **4.2696** | **3.9534** | 9.20M / 11.71M / 12.65M |
| `tekken_64k_15gb_final` (baseline) | 65,044 / 65,536 (99.25%) | 4.7008 | 3.9182 | 3.5081 | 10.64M / 12.76M / 14.25M |
| `tekken_64k_60gb` | 65,027 / 65,536 (99.22%) | 4.7010 | **2.6429** | 3.4890 | 10.64M / 18.92M / 14.33M |

- **Training time:** `super_bpe_64k_60gb` finished in `10,547.1 s` (Stage 2 itself took only `195.8 s`). `tekken_64k_60gb` finished in `8,777.1 s`.
- **Throughput on held-out eval:** `super_bpe_64k_60gb` also encoded faster (`22.45 s` EN / `25.58 s` Code / `24.62 s` Math vs `26.03 s` / `26.86 s` / `27.92 s` for the 15 GB baseline).

---

## Frozen Special Token Layout

The top 256 token IDs (`65280`–`65535`) are strictly reserved for special control tokens and are never consumed by BPE merges:

- `65280`: `<|endoftext|>`
- `65281`: `<|pad|>`
- `65282`–`65284`: `<|fim_prefix|>`, `<|fim_middle|>`, `<|fim_suffix|>`
- `65285`–`65286`: `<|im_start|>`, `<|im_end|>`
- `65287`–`65288`: `<think>`, `</think>`
- `65289`+: `<tool_call>` and remaining reserved slots through `65535` (`<|reserved_232|>`)

---

## Honest Limits & Open Items

1. **`tekken_64k_60gb` code regression:** Scaling plain Tekken BPE from 15 GB to 60 GB regressed Code compression sharply (`3.9182` → `2.6429` B/tok, increasing held-out Code tokens from `12.76M` to `18.92M`). The root cause of that regression has not yet been diagnosed.
2. **GPU proxy Bits-Per-Byte (BPB) test pending:** Higher bytes/token always reduces sequence length, but we have not yet run a matched GPU training-loss / BPB proxy test comparing `super_bpe_64k_60gb` against `tekken_64k_15gb_final`.
3. **In-flight ablation provenance:** The currently running 4-config 4,000-step optimizer ablation (`task-3620`) keeps its existing `outputs/tokenizer_final/` token cache so its numbers stay comparable within that run.
