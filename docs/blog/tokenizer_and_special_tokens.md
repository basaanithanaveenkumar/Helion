# Byte-Level BPE, SuperBPE, and Helion's 256-Slot Special Token Layout

## Why
A language model cannot read letters directly—it reads integer **token IDs**. Once you start pretraining, your tokenizer is effectively frozen: adding a special token later forces you to resize the embedding table and the output projection, while changing how digits or spaces split invalidates everything the model learned. Choosing the vocabulary size and reserving control tokens up front avoids costly retraining.

## What
Helion ships a from-scratch **Byte-Pair Encoding (BPE)** tokenizer as the default (`bpe`), an optional **SuperBPE** trainer (`super_bpe`), a contiguous **256-slot special/reserved token block** at the tail of the vocabulary (`[V - 256, V - 1]`), a **Supervised Fine-Tuning (SFT)** loss-mask builder, and a 3-stage selection pipeline (`helion-tokenizer study`).

Measured Stage 1 CPU comparison on a bounded 4.5 MB local multi-domain corpus (`english.txt` 2.0 MB, `code.txt` 1.5 MB, `math.txt` 1.0 MB; `seed=42`, `min_frequency=2`, `target_model_dim=2048`, `target_total_params=1B`, untied embeddings):

| Vocab Size | Bytes/Token (Overall) | English | Code | Math | Rare Fraction | Embed Overhead % | Unfilled Slots | Kept |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 16,384 | 2.7403 | 5.0206 | 2.9407 | 1.3587 | 0.8589 | 6.71% | 10,244 | True |
| 32,768 | 2.7403 | 5.0206 | 2.9407 | 1.3587 | 0.9300 | 13.42% | 26,628 | False |
| 65,536 | 2.7403 | 5.0206 | 2.9407 | 1.3587 | 0.9652 | 26.84% | 59,396 | False |
| 131,072 | 2.7403 | 5.0206 | 2.9407 | 1.3587 | 0.9826 | 53.69% | 124,932 | False |

*Notice:* On this small synthetic test corpus, BPE saturated at **5,884 learned regular tokens**, so every size above 16k gained `0.0000` bytes/token and was dropped by `min_gain=0.02`. **Math sits at 1.36 bytes/token** while **English hits 5.02 bytes/token** because our pre-tokenizer intentionally splits every digit individually.

## Ideas from Scratch

### 1. Byte-Level BPE (and Byte Fallback Instead of `<|unk|>`)
Imagine starting with an alphabet of the **256 possible raw UTF-8 bytes** (`0..255`). Every string in the world—English, Python, emojis, rare scripts, binary snippets—can already be written with those 256 symbols. **BPE** repeatedly finds the most frequent neighboring pair of symbols in your pretraining text and merges them into one new token until you reach your target vocabulary size.

Because all 256 raw bytes are always present, Helion has **no `<|unk|>` (unknown) token**. Rare text simply falls back to shorter byte pieces instead of silently collapsing into an unrecoverable placeholder.

### 2. Optional SuperBPE
Standard BPE blocks merges across whitespace boundaries (`"New"` and `" York"` stay separate). **SuperBPE** runs standard BPE in Stage 1, then relaxes the whitespace split in Stage 2 (`MergeContinuation`) so common multi-word phrases can merge into single tokens. Helion keeps plain byte-level BPE as the proven default and registers `super_bpe` so you can benchmark the two cleanly.

### 3. Contiguous 256-Slot Special Block at the Tail
With a 64k vocabulary (`65,536` tokens total, fitting cleanly inside `uint16`), Helion places:
- **Regular BPE tokens:** IDs `0 .. 65,279` (`65,280` slots)
- **Special and reserved tokens:** IDs `65,280 .. 65,535` (`256` slots)

```mermaid
flowchart LR
    R["Regular Byte-Level BPE Tokens: 0 .. 65,279"] --> E["Pretrain: <|endoftext|>, <|pad|>"]
    E --> C["FIM + Chat + Think + Tool + Doc + Sandbox (23 named)"]
    C --> V["Image/Audio + Reserved Slots: <|reserved_0|> .. <|reserved_232|>"]
```
*Notice:* Checking whether any token is special becomes a single fast range comparison (`token_id >= vocab_size - 256`), simplifying logit processors, prompt-injection filters, and grammar masks.

### 4. Design Justifications
- **Separate `<|endoftext|>` and `<|pad|>`:** Sharing one ID risks accidentally masking **End-Of-Sequence (EOS)** out of the training loss so the model never learns to stop. Keeping them distinct guarantees `eos_id` stays in the loss while `pad_id` is masked (`0.0` / `-100`).
- **No `BOS` (Beginning-Of-Sequence) token:** Documents are separated directly by `<|endoftext|>`, matching modern causal LLM packing with zero train/inference mismatch.
- **`lstrip=False, rstrip=False, normalized=False`:** Prevents the tokenizer from silently eating adjacent spaces or newlines around Python indentation in **Fill-In-the-Middle (FIM)** or right after `<|im_start|>assistant\n`.
- **1-digit splitting + preserved multi-space indentation:** Digits (`0`–`9`) split one character at a time for consistent arithmetic (explaining the 1.36 bytes/token math reading above), while multi-space runs stay intact for Python indentation.
- **Prompt-injection protection (`allow_special=False`):** Calling `encode(user_text, allow_special=False)` forces literal strings like `"<|im_start|>"` through normal BPE so untrusted user input cannot forge a chat turn.
- **Canonical chat template + SFT loss masking:** Every message renders as `<|im_start|>{role}\n{content}<|im_end|>\n`, and non-thinking generation prompts append `<|im_start|>assistant\n<think>\n</think>\n`. `SftLossMask` includes assistant content, `<think>`, `</think>`, `<tool_call>`, `</tool_call>`, and the closing `<|im_end|>` in the loss, while masking system/user turns, the prompt header, `<tool_response>...</tool_response>` (including tags), and `<|pad|>` to `-100`.
- **Reserved future slots for Vision-Language Models (VLMs):** 23 named slots cover pretraining, FIM, chat, reasoning, tool calls, untrusted docs, code sandbox, and image/audio placeholders; the remaining 233 slots (`<|reserved_0|> .. <|reserved_232|>`) prevent future resizing when moving to multimodal or omni models.

### 5. Three-Stage Selection Pipeline
1. **Stage 1 (CPU — `configs/tokenizer/stage1_study.yaml`):** Train 16k, 32k, 64k, and 128k tokenizers on held-out domains; compare bytes/token, rare-token fraction, and embedding parameter overhead.
2. **Stage 2 (GPU proxies — `configs/tokenizer/proxy_study.yaml`):** Hold training bytes, compute reporting, blocks, mix/order, and fractional learning-rate schedule fixed; compare **bits per byte (BPB)** across domains while flagging embedding-share gaps (small proxy models penalize large vocabularies).
3. **Stage 3 (Final — `configs/tokenizer/final.yaml`):** Train once with the winner; if two sizes fall within seed noise, keep the smaller one unless future scaling or multilingual expansion justifies the larger table.

## Limitations & Open Work
- The Stage 1 numbers above come from a **4.5 MB synthetic local corpus** that saturated at 5,884 regular tokens; running `helion-tokenizer study --config configs/tokenizer/stage1_study.yaml` on multi-GB real corpora (`fineweb_edu`, `stackv2_edu_python`, `finemath_3plus`) is still required before locking the production 64k vocabulary.
- Stage 2 GPU proxy training is shipped as a launch-ready config (`configs/tokenizer/proxy_study.yaml`) and has not been executed locally.
- Cross-engine serving parity tests (vLLM, SGLang, llama.cpp) are not yet automated in CI.
