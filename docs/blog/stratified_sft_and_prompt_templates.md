# Stratified SFT Domain Balancing (40 / 15 / 45) & Unified Prompt Templates

![Helion Stratified SFT Balancing & Unified Prompt Templates](assets/stratified_sft_and_prompt_templates.jpg)
*What to notice: Left — 14 granular SFT domain tags collapse into 3 macro buckets (40% English, 15% Math, 45% Code) and flow through `StratifiedDomainMixer`, which picks whichever domain has the largest cumulative deficit so every 20-sample window matches 8 English / 3 Math / 9 Code. Right — a single `PromptTemplateRegistry` serves both SFT and RL, prepending a domain-aware `system` turn only when the record does not already provide one.*

## Why

During pretraining, Helion protects every batch from random domain drift using deficit-interleaved mixing across English, Code, and Math. In Supervised Fine-Tuning (SFT), plain random sampling over 20+ datasets produces noisy micro-batches—sometimes overloaded with chat, sometimes starved of code or math—and inconsistent prompt formatting between datasets that ship a `system` prompt and datasets that omit one. Reinforcement Learning (RL) faces the same formatting gap when transitioning from SFT checkpoints to verifiable rewards (RLVR), preference optimization, or safety tuning.

## What

1. **`StratifiedDomainMixer`** ([`stratified_domain_mixer.py`](../../src/helion/data/mixing/stratified_domain_mixer.py), registered under `LOADERS["stratified_domain_mixer"]`) maps all 14 granular SFT domain tags into three macro domains and enforces a **40% English / 15% Math / 45% Code** balance via cumulative deficit scheduling.
2. **`sft_stratified_commercial_clean.yaml`** ([`configs/data/mixes/sft_stratified_commercial_clean.yaml`](../../configs/data/mixes/sft_stratified_commercial_clean.yaml)) combines 21 commercial-clean (`clean` / `filter_rows`, zero gated, zero Teacher-ToS) SFT datasets summing strictly to `0.40` English, `0.15` Math, and `0.45` Code.
3. **`PromptTemplateRegistry`** ([`prompt_template_registry.py`](../../src/helion/data/preprocessing/prompt_template_registry.py), registered under `PROCESSORS["prompt_template_registry"]`) backed by [`configs/data/prompt_templates.yaml`](../../configs/data/prompt_templates.yaml) injects concise, format-explicit `system` prompts **only when missing**, keeping native dataset system turns untouched across both `ChatMessageFormatter` (SFT) and `RlRecordFormatter` (RL).
4. **Headline result:** Across deterministic draws (`seed=42`, verified in unit tests), `StratifiedDomainMixer` holds every 20-sample window within **±1 sample** of `8 English / 3 Math / 9 Code`, and `PromptTemplateRegistry` keeps SFT (`SftLossMask` masking `system` tokens with `-100`) and RL prompts byte-for-byte aligned.

---

## 1. How Stratified Deficit Interleaving Works (Beginner Walkthrough)

Imagine you want every 20 flashcards you study to contain **8 English**, **3 Math**, and **9 Code** cards. If you flip a weighted coin each time, you can easily draw 14 English cards and 0 Math cards in a row.

Instead, **deficit interleaving** keeps a simple running scoreboard:

$$\text{deficit}(d) = \text{target}(d) - \frac{\text{count}(d)}{\max(1, \text{total})}$$

At every draw:
1. Compute `deficit(d)` for each active macro domain (`english`, `math`, `code`).
2. Pick the domain with the **largest deficit** (ties break deterministically: `english → math → code`).
3. Draw one example from that domain's dataset pool weighted by its dataset sub-weights.
4. Increment `count(d)` and `total`.

Because any domain that falls behind immediately jumps to the top of the scoreboard, the mixture stays tight inside every short window instead of only converging after millions of samples.

### Macro-Domain Mapping

| Macro Domain | Target Share | Granular Dataset `domain` Tags |
| --- | :---: | --- |
| **English** | `40%` (`0.40`) | `english`, `reasoning`, `safety`, `science`, `medical`, `finance`, `multilingual`, `rag`, `tables` |
| **Math** | `15%` (`0.15`) | `math`, `stem` |
| **Code** | `45%` (`0.45`) | `code`, `sql`, `agentic` |

---

## 2. Unified SFT & RL Prompt Templates

Modern post-training recipes (Qwen3, DeepSeek-R1, Tulu 3, Nemotron) favor **short, literal system prompts** that avoid persona fluff and clearly state output contracts for reasoning (`<think>...</think>`), tool use (`<tool_call>...</tool_call>`), and deterministic RLVR extraction (`\boxed{...}`).

`configs/data/prompt_templates.yaml` defines 8 reusable templates:

| Template Key | Used For | Key Output Contract |
| --- | --- | --- |
| `english_default` | Chat, QA, RAG, tables, multilingual | Clear, accurate, concise answer |
| `english_thinking` | Reasoning / science / `has_thinking=true` | Reason inside `<think>...</think>` first |
| `math_sft` | Math & STEM SFT | Step-by-step derivation, verify calculations |
| `math_rlvr` | Math & STEM RLVR | `<think>...</think>` + final answer in `\boxed{...}` |
| `code_sft` | Code & SQL SFT | Clean, idiomatic fenced code handling edge cases |
| `code_rlvr` | Code & SQL RLVR | `<think>...</think>` + single runnable fenced code block |
| `agentic_tool` | SWE / tool-calling SFT & RL | Valid JSON inside `<tool_call>...</tool_call>`, grounded in `<tool_response>` |
| `safety_default` | Safety & refusal tuning | Clear, concise refusal without lecturing |

### Deduplication & Backward-Compatibility Rule

When `prompt_template` is enabled (`"auto"` or an explicit template key):
1. If the record **already contains any `role == "system"` turn**, keep the dataset's native system turn unchanged—never duplicate or overwrite it.
2. Otherwise, prepend `{"role": "system", "content": resolved_prompt}` before validation and ChatML rendering.
3. Bare `ChatMessageFormatter()` and `RlRecordFormatter()` constructors default to `prompt_template=None` so existing callers and unit tests keep identical behavior until opted in via dataset or mix YAML.
4. In SFT, `SftLossMask` masks the prepended `<|im_start|>system ... <|im_end|>\n` turn with `-100`, so gradients train only on assistant responses.

---

## 3. Limits & What Is Not Run Yet

- **No live GPU SFT run measured yet:** All checks in this PR are deterministic CPU unit/integration tests and schema/license audits against the 21 dataset YAMLs in `sft_stratified_commercial_clean.yaml`.
- **Single-record vs. token-length balance:** `StratifiedDomainMixer` balances **record counts** across the 3 macro domains; because long-CoT math/code traces can be longer than short chat turns, token-weighted loss monitoring per domain (`train/domain_loss/{english,code,math}`) should still be tracked during full SFT runs.
