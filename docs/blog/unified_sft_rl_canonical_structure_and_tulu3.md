# Unified SFT & RL Canonical Structure Contract and 32-Dataset Tulu 3 Expansion

## Why

When a language model moves from Supervised Fine-Tuning (**SFT** — training on example conversations) to Reinforcement Learning (**RL** — training with rewards or preference pairs), it must see the **exact same conversation formatting** in both stages and during inference. Even a tiny drift — a missing trailing newline `\n`, a `tool` message wrapped twice in `<tool_response>`, or a preference response accidentally serialized with `json.dumps()` — wastes compute or silently drops entire datasets.

During our audit of Helion's post-training catalogs (PR #147 for SFT and PR #151 for RL) and while adding the full **Tulu 3** dataset family from AllenAI, we found three concrete format bugs and a `wildjailbreak` column mismatch that broke message-list preference sets and drifted away from `SftLossMask`.

## What

We introduced one shared contract — **`CanonicalSampleValidator`** (`@PROCESSORS.register("canonical_sample_validator")`) — backed both `ChatMessageFormatter` and `RlRecordFormatter` with it, fixed `SftLossMask` tool-response wrapping parity, and expanded Helion's Tulu 3 coverage to **all 32 datasets** (`25` new: `8` SFT + `17` preference/DPO):

- **291 total post-training YAMLs:** `138` SFT (`+8`) and `153` RL (`+17`).
- **32 Tulu 3 datasets registered:** `7` already existed across PR #147 (`2`) and PR #151 (`5`), plus `25` newly registered under `ODC-By 1.0` with `NOTICE.md` attributions.
- **Exact byte-for-byte & token-ID parity** between `CanonicalSampleValidator.render_messages(...)` and `SftLossMask.encode_conversation(...)` (including pre-wrapped `<tool_response>` tool turns).
- **1,907 passing tests** (all data, catalog, mask, and canonical validator tests green; excludes one pre-existing `origin/main` test bug in `test_hf_run_syncer.py` noted under Limits).

![Helion Unified SFT & RL Data Contract](assets/unified_sft_rl_canonical_structure_diagram.jpg)
*Figure 1 — One canonical ChatML pipeline shared across all 138 SFT and 153 RL datasets (32 Tulu 3). Notice how raw Hugging Face records pass through `CanonicalSampleValidator` once before splitting into exact `SftLossMask` training sequences and `<|im_start|>assistant\n` rollout prefixes.*

---

## Starting from Scratch: What a Chat Template Is

A language model does not understand Python dictionaries like `{"role": "user", "content": "Hi"}`. It only reads a flat stream of token IDs. To tell the model where one speaker ends and another begins, Helion uses **ChatML** (Chat Markup Language) delimiters from `SpecialTokens`:

```text
<|im_start|>system
Be concise.<|im_end|>
<|im_start|>user
What is 2 + 2?<|im_end|>
<|im_start|>assistant
4<|im_end|>
```

Notice the trailing newline `\n` after every `<|im_end|>`. During **SFT**, Helion gives the model the full conversation and masks non-assistant tokens with `-100` in `SftLossMask` so the model only learns to predict the assistant's reply, `<think>...</think>` reasoning, `<tool_call>...</tool_call>` calls, and closing `<|im_end|>`. During **RL rollouts** (e.g., **RLVR** — Reinforcement Learning with Verifiable Rewards) and live inference, we feed the prompt ending with the exact generation prefix:

```text
<|im_start|>system
Be concise.<|im_end|>
<|im_start|>user
What is 2 + 2?<|im_end|>
<|im_start|>assistant
```

If SFT drops the trailing `\n` or RL omits `<|im_start|>assistant\n`, the model receives out-of-distribution boundaries it never trained on.

---

## Three Real Bugs We Caught and Fixed

### 1. Tulu 3 Message-List Preferences Turned Into Raw JSON (or Dropped 100%)

In datasets like Tulu 3, TRL, RLHFlow, and UltraFeedback, `chosen` and `rejected` are often **OpenAI-style message lists** with no top-level `prompt` column:

```json
{
  "chosen": [
    {"role": "user", "content": "Say hi"},
    {"role": "assistant", "content": "Hello!"}
  ],
  "rejected": [
    {"role": "user", "content": "Say hi"},
    {"role": "assistant", "content": "meh"}
  ]
}
```

- **Before (`RlRecordFormatter`):** `_to_text()` called `json.dumps(val)` on message lists, emitting raw JSON strings — and because no top-level `prompt` key existed, it dropped **100% of rows**.
- **After (`CanonicalSampleValidator.extract_preference_pair`):** Detects OpenAI message lists, verifies `chosen[:-1] == rejected[:-1]` (even preserving `system` turns when a bare string `prompt` lacks them), extracts clean `chosen = "Hello!"` and `rejected = "meh"`, and renders the shared prompt with `<|im_start|>assistant\n`.

### 2. SFT vs `SftLossMask` Drift & Prompt-Injection Gaps

- **Before (`ChatMessageFormatter`):** Joined turns with `"\n".join(turns)` (missing the trailing `\n` after the final `<|im_end|>`), skipped `<tool_response>` wrapping on `role == "tool"`, accepted `user`-only rows with zero assistant gradient, and did not check for unbalanced `<think>`/`<tool_call>` tags or injected `<|im_end|>` control tokens inside untrusted text.
- **Before (`SftLossMask`):** Unconditionally wrapped `role == "tool"` content in `<tool_response>...</tool_response>`, double-wrapping turns that were already tagged.
- **After:** Both delegate to one contract. `SftLossMask._encode_masked_turn` strips an outer `<tool_response>...</tool_response>` pair before re-wrapping once, guaranteeing byte-for-byte and token-ID parity.

### 3. Cold Review Catch: `allenai/wildjailbreak` & Double `<think>` Wrapping

Our Section 11 independent cold review caught two subtle issues before merging:

1. **`wildjailbreak.yaml` silent drop:** `configs/data/datasets/sft/wildjailbreak.yaml` sets `text_field: adversarial` with `message_format: auto`, but `_PROMPT_KEYS` lacked `"adversarial"` and `"vanilla"`. Adding both keys prevents silently dropping every WildJailbreak row.
2. **Double `<think>` wrapping:** `CanonicalSampleValidator._merge_reasoning` now checks `"<think>" in content` in addition to `"<think>" in stripped` so pre-wrapped assistant reasoning is never wrapped twice.

---

## Tulu 3 Coverage: All 32 Datasets

Every dataset uses `license: odc-by` (`requires_attribution: true`, recorded in `NOTICE.md`) with strict commercial compliance gating:

| Group | Count | Compliance Tier | Default State |
| :--- | ---: | :--- | :--- |
| Existing SFT (`personas-math`, `personas-if`) | 2 | `teacher_tos` | `enabled: false` (opt-in) |
| Existing RL (`RLVR-GSM`, `RLVR-MATH`, `RLVR-IFeval`, `Mixed-Constraints`, `wildguardmix`) | 5 | `4 clean` / `1 gated` | `enabled: true` (`wildguardmix` requires HF token) |
| **New SFT** (`coconot`, `tulu-3-hard-coded-10x`) | 2 | `clean` | `enabled: true` |
| **New SFT** (`wildjailbreak`) | 1 | `gated` | `enabled: true` (`requires_hf_token: true`) |
| **New SFT** (`sft-mixture`, `math-grade`, `algebra`, `code`, `wildchat-unused`) | 5 | `teacher_tos` | `enabled: false` (opt-in) |
| **New Preference / DPO** (`llama-3.1-tulu-3-{8b,70b,405b}-preference-mixture`, `pref-personas-if`, `wildchat-ultrafeedback`, `sft-prompts-ultrafeedback`, `sft-reused-off-policy`, 5× `on-policy-8b`, 5× `on-policy-70b`) | 17 | `teacher_tos` | `enabled: false` (opt-in) |
| **Total Tulu 3** | **32** | **`6 clean` / `2 gated` / `24 teacher_tos`** | Clean mixes exclude `teacher_tos` & `gated` |

---

## Verification & Honest Limits

- **Unit & Catalog Tests:** `test_canonical_sample_validator.py` (Section 10 blind tests), `test_chat_message_formatter.py`, `test_rl_record_formatter.py`, `test_sft_loss_mask.py`, `test_sft_dataset_catalog.py` (`138` SFT YAMLs), `test_rl_dataset_catalog.py` (`153` RL YAMLs), and `test_rl_stream_dataset.py` all pass.
- **Static Checks:** `ruff check src tests` (`0` errors) and `mypy --follow-imports=silent` on all 5 touched source files (`0` errors). Every source file stays under `200` lines (`canonical_sample_validator.py`: `198`, `chat_message_formatter.py`: `120`, `rl_record_formatter.py`: `196`, `sft_loss_mask.py`: `134`).
- **Known Limits (Unchanged Outside Scope):**
  1. `tests/training/engine/test_hf_run_syncer.py::test_push_once_spawns_separate_cpu_subprocess` fails on `origin/main` (commit `5d19f21`) because `_run_upload_subprocess` does not set `CUDA_VISIBLE_DEVICES=""` for custom test `worker_fn` callables. It was left untouched to keep this PR surgical.
  2. Live Hugging Face streaming validation was not run over the network in this offline unit-test pass; dataset YAMLs follow upstream Tulu 3 schemas and rely on `CanonicalSampleValidator` to drop malformed rows at stream time.
