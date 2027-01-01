# 130 Curated Commercial-Permissive SFT & Mid-Training Annealing Datasets

![Helion 130-Dataset Commercial-Permissive SFT Pipeline](assets/sft_130_datasets_pipeline_diagram.jpg)

## Why

After pretraining a base language model, Supervised Fine-Tuning (SFT) and mid-training annealing teach it to follow instructions, reason step-by-step, write and debug code, call tools, and answer safely across languages and domains. Public SFT datasets on Hugging Face often mix permissive repos with non-commercial (`CC-BY-NC`), share-alike (`CC-BY-SA`), copyleft (`GPL`), or restrictive teacher-model Terms of Service (ToS). Without explicit gating in code and config, it is easy to accidentally train on restricted rows or lose track of attributions.

## What

We added **130 curated SFT & mid-training annealing dataset configs** (125 main + 5 bonus `#126..#130`) under `configs/data/datasets/sft/`, wired them into Helion's existing `LicensePolicy` + `DatasetSpec` + `HfTextDataset` + `WeightedDatasetStreamer` pipeline, and introduced `ChatMessageFormatter` (`@PROCESSORS.register("chat_message_formatter")`) to normalize `messages`, `conversations`, and prompt/response schemas into `<|im_start|>role\ncontent<|im_end|>` while preserving `<think>...</think>` blocks.

- **By compliance tier:** `100` `clean`, `18` `filter_rows`, `2` `gated` (`requires_hf_token: true`), and `10` `teacher_tos` (`enabled: false`, strictly opt-in).
- **By category:** `24` `general_reasoning`, `19` `math`, `28` `code_swe`, `13` `agentic_tool`, `25` `instruct_chat`, and `21` `domain_safety_multilingual`.
- **Two validated mixes:** `configs/data/mixes/sft_commercial_clean.yaml` (100% `clean` + `filter_rows`, zero `teacher_tos`, zero `gated`) and `configs/data/mixes/midtrain_annealing_sft.yaml` (75% pretrain/textbook annealing + 25% verified SFT/reasoning).

## How It Works

1. **License Policy & Notices (`configs/data/license_policy.yaml`, `NOTICE.md`)**
   Added `openmdw-1.1`, `nvidia-open-model`, `nvidia-open-data`, and `mixed-permissive` (with lowercase aliases) to both `allowed_licenses` and `attribution_required`. All `denied_patterns` (`nc`, `non-commercial`, `sa`, `share-alike`, `gpl`, `agpl`, `lgpl`, `gated`, `unknown`) remain strictly enforced.
2. **Backward-Compatible Schema (`DatasetSpec`)**
   Extended `DatasetSpec` with `compliance_tier` (default `"clean"`), `sft_category` (default `None`), `has_thinking` (default `False`), and `message_format` (default `"text"`). All existing pretraining YAML files continue to work unchanged.
3. **Chat Normalization (`ChatMessageFormatter`)**
   Registered under `@PROCESSORS.register("chat_message_formatter")`. It maps ShareGPT aliases (`human` → `user`, `gpt` → `assistant`), formats OpenAI `messages`, ShareGPT `conversations`, and prompt/response fields into `<|im_start|>role\ncontent<|im_end|>`, and wraps `reasoning_content`/`thinking` fields in `<think>...</think>` without double-wrapping existing tags.
4. **Runtime Gating (`HfTextDataset`)**
   - Rejects `license: mixed-permissive` without a `license_field` (`ConfigSchemaError`).
   - Passes `token=True` to `load_dataset` and `HfFileSystem` when `requires_hf_token: true`.
   - Applies `allowed_sources` and `exclude_sources` filters alongside per-record license filtering.
   - Leaves `message_format: text` behavior 100% unchanged for existing pretraining datasets.

## Compliance Tiers & Excluded Traps

| Compliance Tier | Count | `enabled` Default | Rule |
| --- | ---: | --- | --- |
| `clean` | 100 | `true` | Permissive commercial license at repo level |
| `filter_rows` | 18 | `true` | Must define `license_field` or source/license filter lists |
| `gated` | 2 | `true` | Sets `requires_hf_token: true` (`token=True` at load time) |
| `teacher_tos` | 10 | `false` | Opt-in only; raises `LicenseViolationError` if instantiated |

Eight restricted repos are **never registered** anywhere under `configs/data/datasets/sft/`: `MegaScience/MegaScience`, `KodCode/KodCode-V1*`, `TIGER-Lab/WebInstructFull`, `a-m-team/AM-DeepSeek-Distilled-40M`, `davincimath/davinci-math`, `HuggingFaceH4/no_robots`, `databricks/databricks-dolly-15k`, and `teknium/OpenHermes-2.5`.

## Validated Mixes

- `configs/data/mixes/sft_commercial_clean.yaml`: 25 datasets across all 6 categories (`0.22` reasoning, `0.18` math, `0.22` code/SWE, `0.12` agentic/tool, `0.16` instruct/chat, `0.10` domain/safety/multilingual). Weights sum to `1.0`.
- `configs/data/mixes/midtrain_annealing_sft.yaml`: `75%` pretrain/textbook annealing (`finepdfs_edu`, `finemath_4plus`, `nemotron_mind`, `stack_edu`, `finephrase`) + `25%` verified commercial-clean SFT/reasoning. Weights sum to `1.0`.

## Honest Limits

- Full live Hugging Face streaming of all 130 repos is not run in unit tests; schema, license policy, formatting, filtering, and mix validation are verified offline.
- `filter_rows` datasets that use `exclude_sources` rely on each upstream dataset's `source` column matching the configured blocklist; operators should verify upstream column schemas before launching a multi-billion-token SFT run.
