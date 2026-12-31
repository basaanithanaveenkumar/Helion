# 136 Commercial-Permissive RL Datasets & Decoupled Streaming Pipeline

## Why
Post-training a language model with **Reinforcement Learning (RL)** is easy to break on two quiet bugs: legal contamination and mixed data streams. Many popular RL datasets carry non-commercial clauses (`CC-BY-NC`), share-alike terms (`CC-BY-SA`), or legacy Python loader scripts that download gigabytes before failing. At the same time, **Reinforcement Learning with Verifiable Rewards (RLVR)**—where the model generates fresh answers and a checker scores them—needs only `{domain, prompt, verifier_target}`, whereas offline **Direct Preference Optimization (DPO)** and **Reward Modeling (RM)** need `{domain, prompt, chosen, rejected}` pairs or ratings. Mixing both schemas into one loader wastes rollout worker memory and risks training on disallowed rows.

## What
Helion now registers **136 verified Hugging Face RL datasets** under `configs/data/datasets/rl/` (all using licenses already allowed by `configs/data/license_policy.yaml`), backed by a zero-disk streaming pipeline and two decoupled commercial-clean mixes:
- **Catalog (`136` YAMLs):** `106` `clean`, `14` `filter_rows`, `3` `gated` (`requires_hf_token: true`), and `13` `teacher_tos` (`enabled: false`), with **0** of the **8** excluded license/loader traps.
- **Licenses (`136` total):** `55` `cc-by-4.0`, `40` `apache-2.0`, `29` `mit`, `11` `odc-by` (including `#77` normalized from `ODC-By / MIT`), and `1` `cc0` (`#33` `PrimeIntellect/Multi-SWE-RL-Verified`, ByteDance notice in `NOTICE.md`). All **67** attribution/notice entries are recorded in `NOTICE.md`.
- **Code (`4` files, all `<= 200` lines):** backward-compatible `DatasetSpec` fields (`47` lines), `RlRecordFormatter` (`196` lines, `@PROCESSORS.register("rl_record_formatter")`), `RlStreamDataset` (`179` lines, `@DATASETS.register("hf_rl")`), and `RlStreamMixer` (`190` lines, `@LOADERS.register("rl_stream_mixer")`).
- **Decoupled mixes:** `rlvr_commercial_clean.yaml` (`17` clean RLVR sets, weight sum `1.00`) and `rl_preference_commercial_clean.yaml` (`14` clean offline preference/RM/safety sets, weight sum `1.00`). Existing `hf_text_dataset.py`, `license_policy.yaml`, `rl_dpo.yaml`, and pretrain/SFT dataset YAMLs are untouched.

![Helion 136 RL Datasets Commercial Streaming Pipeline](assets/rl_136_datasets_pipeline_diagram.jpg)
*Notice how online RLVR prompts and offline preference/reward-model pairs never merge inside the same mixer, and how `teacher_tos` (disabled) and `gated` (token-required) tiers stay outside both default commercial-clean mixes.*

## Ideas from Scratch

### 1. Online RLVR vs Offline Preference Alignment (Worked Example)
Imagine teaching a student to solve arithmetic:
- **Online RLVR** (used by **Group Relative Policy Optimization (GRPO)**, **Decoupled Clip and Dynamic Sampling Policy Optimization (DAPO)**, and **Proximal Policy Optimization (PPO)**) hands the student a problem and a secret answer key:
  ```json
  {"domain": "math", "prompt": "What is 17 * 6?", "verifier_target": "102"}
  ```
  The model writes several attempts live, and a programmatic checker awards `1` for `102` and `0` otherwise.
- **Offline Preference / Reward Modeling** (used by DPO, **Odds Ratio Preference Optimization (ORPO)**, **Kahneman-Tversky Optimization (KTO)**, **Outcome Reward Models (ORM)**, **Generative Reward Models (GenRM)**, and **Process Reward Models (PRM)**) hands the trainer pre-written comparisons or ratings:
  ```json
  {"domain": "preference", "prompt": "Explain caching simply.", "chosen": "...", "rejected": "..."}
  ```

`RlStreamMixer` groups `rl_stream_type` into two disjoint families:
- `"rlvr"` -> online `"rlvr"` family (84 datasets: `#1..#82`, plus RLVR safety `#129..#130`).
- `"preference"`, `"reward_model"`, `"safety"` -> offline `"preference"` family (52 datasets: `#83..#128`, `#131..#136`).

If a mix tries to combine any `"rlvr"` dataset with any `"preference"`, `"reward_model"`, or `"safety"` dataset, `RlStreamMixer` raises `ConfigSchemaError` immediately.

### 2. Data Flow & Compliance Gates
```mermaid
flowchart LR
    Y["configs/data/datasets/rl/*.yaml (136)"] --> D["RlStreamDataset (hf_rl, streaming=True)"]
    D --> L["LicensePolicy + enabled + compliance_tier"]
    L --> F["RlRecordFormatter (row filters + 0.05..0.85 band)"]
    F -->|rlvr| MR["RlStreamMixer (rlvr_commercial_clean: 17 sets)"]
    F -->|preference / reward_model / safety| MP["RlStreamMixer (rl_preference_commercial_clean: 14 sets)"]
```
*Notice that `load_dataset(..., streaming=True)` is only called with `token=True` when `requires_hf_token: true`, and never downloads shards to disk.*

### 3. Catalog Breakdown (Verified Counts)

| Category (`rl_category`) | Count | Range | Default `rl_stream_type` |
| --- | --- | --- | --- |
| `math_rlvr` | 24 | `#1..#24` | `rlvr` |
| `code_swe_rlvr` | 19 | `#25..#43` | `rlvr` |
| `agentic_tool_rlvr` | 19 | `#44..#62` | `rlvr` |
| `if_logic_rlvr` | 20 | `#63..#82` | `rlvr` |
| `preference_dpo` | 30 | `#83..#112` | `preference` |
| `reward_modeling` | 16 | `#113..#128` | `reward_model` |
| `safety_guardrail` | 8 | `#129..#136` | `rlvr` (`#129..#130`), `safety` (`#131..#136`) |
| **Total** | **136** | `#1..#136` | `84` online / `52` offline |

| Compliance Tier (`compliance_tier`) | Count | Runtime Behavior |
| --- | --- | --- |
| `clean` | 106 | Enabled by default; allowed in commercial-clean mixes |
| `filter_rows` | 14 | Enabled; requires explicit `license_field` or row filters (`#3`, `#35`, `#38..#40`, `#78..#80`, `#109..#112`, `#119..#120`) |
| `gated` | 3 | Enabled with `requires_hf_token: true` (`#10`, `#11`, `#136`); excluded from default mixes |
| `teacher_tos` | 13 | Disabled (`enabled: false`, `#99..#108`, `#125..#127`); raises `LicenseViolationError` unless opted in |

### 4. Difficulty-Band & Row-Level Filtering
In critic-free RLVR (like GRPO), prompts that a model solves **0%** or **100%** of the time give identical rewards across a group and zero learning signal. Two datasets ship precomputed solve rates:
- `SynthLabsAI/Big-Math-RL-Verified` (`#10`): `solve_rate_field: llama8b_solve_rate`, `filters: {min_solve_rate: 0.05, max_solve_rate: 0.85}`.
- `PrimeIntellect/INTELLECT-3-RL` (`#57`): `solve_rate_field: avg@8_qwen3_4b` (and `RlRecordFormatter` supports trailing-asterisk prefix matching such as `avg@8_*`), `filters: {min_solve_rate: 0.05, max_solve_rate: 0.85}`.

Missing, `None`, `bool`, non-numeric, `NaN`, or `Inf` solve rates return `False` so bad metadata never slips through.

For `filter_rows` datasets, `RlRecordFormatter.passes_row_filters(...)` applies three inline checks before normalization:
- **Per-row license** via `LicenseFilter` (`license_field` + optional `allowed_record_licenses`; missing fails closed).
- **Source allow/deny** (`source_field`, `allowed_sources`, `exclude_sources`).
- **Generator model allow/deny** (`model_fields`, `allowed_models`, `exclude_models`).

Exact Hugging Face loading overrides are pinned in YAML: `#8` (`subset: all`), `#19` (`subset: main`), `#61` (`data_files: hotpotqa_train.parquet`), `#100` (`split: train_prefs`), `#115` (`subset: preference`), and `#136` (`subset: wildguardtrain`).

### 5. Default Commercial-Clean Mixes
Both mixes use `stages: {stable: [...]}` so they stay compatible with existing `tests/data/mixing/test_mixture_sampler.py`:
- **`configs/data/mixes/rlvr_commercial_clean.yaml` (`17` datasets, weight sum `1.00`):** Math `0.30`, Code & Software Engineering (SWE) `0.28`, Agentic / Tool / Search `0.20`, Instruction-Following (IF) / Logic `0.14`, Safety RLVR `0.08`.
- **`configs/data/mixes/rl_preference_commercial_clean.yaml` (`14` datasets, weight sum `1.00`):** Preference / DPO `0.45`, Reward Modeling / GenRM / PRM `0.40`, Offline Safety `0.15`.

## Excluded Traps
Eight widely used repos are explicitly absent from `configs/data/datasets/rl/`: `PKU-Alignment/PKU-SafeRLHF` (`CC-BY-NC-4.0`), `PKU-Alignment/BeaverTails` (`CC-BY-NC-4.0`), `berkeley-nest/Nectar` (non-commercial), `argilla/distilabel-intel-orca-dpo-pairs` (`CC-BY-NC-4.0`), `K-and-K/knights-and-knaves` (`CC-BY-NC-SA-4.0`), `HuggingFaceH4/stack-exchange-preferences` (`CC-BY-SA-4.0`), `openai/summarize_from_feedback` (legacy `.py` loader), and `openai/webgpt_comparisons` (legacy `.py` loader).

## Limitations & Open Work
- No live Hugging Face Hub streaming was executed during implementation or tests; all unit, dataset, mixer, and catalog tests run offline on CPU using mocked iterables and local YAML validation.
- Raw column names vary across 136 upstream repos; `RlRecordFormatter` provides configurable overrides plus common fallback keys, so live runs should inspect a small sample per dataset before long training jobs.
- Inline `filter_rows` predicates depend on upstream metadata columns being accurate; commercial deployments should still perform legal review on third-party corpora.
- `RlStreamMixer` removes exhausted streams cleanly rather than cycling indefinitely; multi-epoch RL training requires re-iterating the mixer externally.
- Neither default commercial-clean mix enables `gated` or `teacher_tos` datasets; opting into them requires explicit config/code overrides.
