# Helion Pretraining Datasets

All datasets configured under [`configs/data/datasets/`](../configs/data/datasets/), gated by [`configs/data/license_policy.yaml`](../configs/data/license_policy.yaml). Every enabled dataset uses a **commercial-friendly permissive license** (`MIT`, `Apache-2.0`, `BSD`, `CC0`, `0BSD`, `ISC`, `Unlicense`, `CC-BY-4.0`, or `ODC-By`).

> **Token count note:** Only subset names explicitly pinned in the YAML (e.g., `sample-10BT`) specify a fixed token count in this repo. Datasets marked *Unpinned (streamed)* stream directly from Hugging Face without a hardcoded token cap in the config.

## Dataset Registry Table

| Dataset | HF Repository (`subset`) | Description | Amount of Tokens / Size | Domain | License | Attribution | Enabled |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: | :---: |
| **`common_corpus`** | `PleIAs/common_corpus` | Permissively licensed public-domain / CC0 / CC-BY-4.0 English corpus (record-level license filtered). | Unpinned (streamed) | `english` | `cc-by-4.0` (filtered: PD, CC0, CC-BY-4.0) | Yes | Yes |
| **`cosmopedia`** | `HuggingFaceTB/cosmopedia` (`web_samples_v2`) | Synthetic educational web samples generated for LLM pretraining. | Unpinned (streamed) | `english` | `apache-2.0` | No | Yes |
| **`mixturevitae`** | `ontocord/MixtureVitae-v1` | Tier-1 curated open-license pretraining corpus (`allowed_tiers: [tier1, "1"]`). | Unpinned (streamed) | `english` | `cc-by-4.0` (record-level filtered) | Yes | Yes |
| **`fineweb_edu`** | `HuggingFaceFW/fineweb-edu` (`sample-10BT`) | Educational web text filtered to `int_score >= 3`. Used for validation & benchmark mix. | **`10B` tokens** (raw subset, pre-filter) | `english` | `odc-by` | Yes | Yes |
| **`fineweb_edu_4plus`** | `HuggingFaceFW/fineweb-edu` (`sample-10BT`) | Higher-quality subset of FineWeb-Edu filtered to `int_score >= 4`. Used in benchmark anneal stage. | Subset of **`10B` tokens** (`int_score >= 4`) | `english` | `odc-by` | Yes | Yes |
| **`stackv2_edu_python`** | `common-pile/stackv2_edu_filtered` | Educational Python source code shards (`stack-edu-0074..0082.json.gz`), filtered to Python & permissive record licenses. | Unpinned (9 shards; 20 GB cached locally for tokenizer study) | `code` | `apache-2.0` (filtered: CC0, 0BSD, MIT, Apache-2.0, BSD-2/3, ISC, Unlicense) | No | Yes |
| **`the_stack_dedup_python`** | `bigcode/the-stack-dedup` (`data/python`) | Deduplicated Python source code. **Disabled by default** (gated behind HF Terms of Use). | Unpinned (disabled) | `code` | `gated` (record filter ready if enabled) | No | **No** |
| **`ultradata_code`** | `openbmb/UltraData-Code` | Curated code pretraining corpus. | Unpinned (streamed) | `code` | `apache-2.0` | No | Yes |
| **`finemath_3plus`** | `HuggingFaceTB/finemath` (`finemath-3plus`) | Web math text scored 3+ for mathematical quality. Used for validation & benchmark mix. | Unpinned (20 GB cached locally for tokenizer study) | `math` | `odc-by` | Yes | Yes |
| **`finemath_4plus`** | `HuggingFaceTB/finemath` (`finemath-4plus`) | Higher-quality subset of FineMath scored 4+. Used in benchmark anneal stage. | Unpinned (streamed) | `math` | `odc-by` | Yes | Yes |
| **`ultradata_math`** | `openbmb/UltraData-Math` | Curated mathematics pretraining corpus. | Unpinned (streamed) | `math` | `apache-2.0` | No | Yes |
| **`numinamath_cot`** | `AI-MO/NuminaMath-CoT` | Chain-of-thought math solutions (`solution` field). Used in anneal stage. | Unpinned (streamed) | `math` | `apache-2.0` | No | Yes |
| **`openthoughts3`** | `open-thoughts/OpenThoughts3-1.2M` | Math/reasoning traces (`conversations` field). Used in anneal stage. | **~1.2M examples** (repo name; token count unpinned) | `math` | `apache-2.0` | No | Yes |

## Newly Added: Nemotron & Permissive Open Pretraining Datasets

### Nemotron Tier 1 — Attribution Only (`CC-BY-4.0`, Enabled)
| Dataset | HF Repository | Description | Amount of Tokens / Size | Domain | License | Attribution | Enabled |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: | :---: |
| **`nemotron_mind`** | `nvidia/Nemotron-MIND` | Multi-turn synthetic math dialogues derived from `ODC-By` OpenWebMath. | **138B+ tokens** | `math` | `cc-by-4.0` | Yes | Yes |
| **`open_math_instruct_2`** | `nvidia/OpenMathInstruct-2` | Math instruction-tuning problem/solution pairs. | **~14M pairs** | `math` | `cc-by-4.0` | Yes | Yes |
| **`helpsteer2`** | `nvidia/HelpSteer2` | Human-annotated helpfulness/preference ratings (no restricted teacher pass-through). | Unpinned (streamed) | `english` | `cc-by-4.0` | Yes | Yes |
| **`helpsteer3`** | `nvidia/HelpSteer3` | Human-annotated preference, feedback, and edit data. | Unpinned (streamed) | `english` | `cc-by-4.0` | Yes | Yes |

### Nemotron Tier 2 — Filtering / Teacher Review Required (`CC-BY-4.0`, Disabled by Default)
| Dataset | HF Repository | Description | Amount of Tokens / Size | Domain | License / Conditions | Enabled |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: |
| **`nemotron_post_training_v2`** | `nvidia/Nemotron-Post-Training-Dataset-v2` | Multilingual SFT/RL reasoning & code post-training dataset. Record filter excludes `CC-BY-SA` StackOverflow rows. | Unpinned (streamed) | `english` | `cc-by-4.0` + gated + Qwen/DeepSeek notices | **No** |

*(Skipped: `nvidia/Llama-Nemotron-Post-Training-Dataset` — carries Meta's Llama Community License naming & 700M MAU pass-through terms.)*

### Nemotron Tier 3 — `NVIDIA Open Data License` (Gated, Disabled by Default)
Commercial model training and **full ownership of trained weights/outputs** are permitted; **raw dataset redistribution is prohibited**. Enable only after accepting the HF gate and updating `configs/data/license_policy.yaml`.

| Dataset | HF Repository | Description | Amount of Tokens / Size | Domain | License | Enabled |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: |
| **`nemotron_cc_math_v1`** | `nvidia/Nemotron-CC-Math-v1` | Web-scale LaTeX-preserving math pretraining corpus (Common Crawl). | **133B+ tokens** | `math` | `gated` (NVIDIA Open Data) | **No** |
| **`nemotron_cc_code_v1`** | `nvidia/Nemotron-CC-Code-v1` | High-quality web code pretraining corpus (Common Crawl). | **427.9B tokens** | `code` | `gated` (NVIDIA Open Data) | **No** |
| **`nemotron_pretraining_code_v1`** | `nvidia/Nemotron-Pretraining-Code-v1` | Curated permissively licensed GitHub + synthetic code corpus. | Unpinned (streamed) | `code` | `gated` (NVIDIA Open Data) | **No** |

### Additional Permissive Open Pretraining Corpora (Discovered on HF, Enabled)
| Dataset | HF Repository | Description | Amount of Tokens / Size | Domain | License | Attribution | Enabled |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: | :---: |
| **`dclm_baseline`** | `mlfoundations/dclm-baseline-1.0` | DataComp-LM curated, deduplicated, fastText-filtered web pretraining corpus. | **~4T tokens** | `english` | `cc-by-4.0` | Yes | Yes |
| **`dolma`** | `allenai/dolma` | AI2 multi-source pretraining mix (web, peS2o papers, code, books, wiki). | **~3T tokens** | `english` | `odc-by` | Yes | Yes |
| **`finepdfs`** | `HuggingFaceFW/finepdfs` | Layout-aware OCR PDF pretraining corpus extracted from Common Crawl. | **~3T tokens** | `english` | `odc-by` | Yes | Yes |
| **`open_web_math`** | `open-web-math/open-web-math` | LaTeX-rich mathematical web documents filtered from Common Crawl. | **~14.7B tokens** | `math` | `odc-by` | Yes | Yes |

*(Template file `configs/data/datasets/example.yaml` is excluded as a reference template.)*

---

## Pretraining Mixtures

### Stage 1 — Base Pretraining (Default: `configs/data/mixes/pretrain.yaml`)
- **Stable stage (`0% → 87.5%`):** `common_corpus` `25%` · `cosmopedia` `20%` · `mixturevitae` `20%` · `stackv2_edu_python` `15%` · `ultradata_code` `10%` · `ultradata_math` `10%`
- **Anneal stage (`87.5% → 100%`):** `common_corpus` `20%` · `cosmopedia` `20%` · `mixturevitae` `15%` · `stackv2_edu_python` `15%` · `ultradata_code` `10%` · `ultradata_math` `8%` · `numinamath_cot` `6%` · `openthoughts3` `6%`
- **Additional registered Stage 1 streaming datasets:** `fineweb` (`15T+` tok, `odc-by`), `fineweb_2` (`~20T` tok, `odc-by`), `smollm_corpus` (`~265B` tok, `odc-by`), `nemotron_pretraining_code_v3` (`173B` tok, `cc-by-4.0`).

### Stage 1 Benchmark (`configs/data/mixes/pretrain_benchmark.yaml`)
- **Stable stage (`0% → 87.5%`):** `fineweb_edu` `70%` · `stackv2_edu_python` `20%` · `finemath_3plus` `10%`
- **Anneal stage (`87.5% → 100%`):** `fineweb_edu_4plus` `52.5%` · `stackv2_edu_python` (`min_chars: 500`) `25%` · `finemath_4plus` `22.5%`

### Stage 2 — Mid-Training / Annealing (`configs/data/mixes/midtrain.yaml`)
- **Stable:** `finepdfs_edu` `25%` (`odc-by`, 49.5M+ docs) · `finemath_4plus` `20%` (`odc-by`) · `nemotron_mind` `20%` (`cc-by-4.0`) · `stack_edu` `20%` (`apache-2.0` + record filter, ~125B tok) · `finephrase` `15%` (`odc-by`).
- **Anneal:** `finepdfs_edu` `25%` · `finemath_4plus` `25%` · `nemotron_mind` `25%` · `stack_edu` `25%`.

### Stage 3 — SFT & Dual-Mode Reasoning (`configs/data/mixes/sft.yaml`)
- **Stable:** `smoltalk2` `30%` (`apache-2.0`, 8.61M rows) · `mixture_of_thoughts` `25%` (`apache-2.0`, ~350K traces) · `nemotron_sft_math_v4` `15%` (`cc-by-4.0`) · `nemotron_sft_swe_v3` `12%` (`cc-by-4.0`) · `nemotron_agentic_v1` `10%` (`cc-by-4.0`) · `ultrachat_200k` `5%` (`mit`) · `nemotron_sft_cuda_v1` `3%` (`cc-by-4.0`).
- **Anneal:** `smoltalk2` `35%` · `mixture_of_thoughts` `25%` · `openr1_math_220k` `15%` (`apache-2.0`) · `nemotron_sft_swe_v3` `15%` · `nemotron_agentic_v1` `10%`.
- **Also registered:** `smoltalk` (`apache-2.0`, ~1.1M conversations).

### Stage 4 — Preference Alignment & RLVR (`configs/data/mixes/rl_dpo.yaml`)
- **Stable:** `helpsteer3` `30%` (`cc-by-4.0`) · `ultrafeedback_binarized` `25%` (`mit`, ~64K pairs) · `dapo_math_17k` `20%` (`apache-2.0`, 34.8K rows) · `verifiable_coding_python` `15%` (`apache-2.0`, 15.1K problems) · `nemotron_rl_nano_blend` `10%` (`cc-by-4.0`, 58K prompts).
- **Anneal (RLVR):** `dapo_math_17k` `40%` · `verifiable_coding_python` `35%` · `nemotron_rl_nano_blend` `25%`.

### Intentionally Excluded (Non-Commercial / Copyleft / Llama Pass-Through)
- `HuggingFaceH4/no_robots` (`CC-BY-NC-4.0` — non-commercial)
- `HuggingFaceFW/finewiki` (`CC-BY-SA-4.0` — share-alike copyleft)
- `nvidia/Llama-Nemotron-Post-Training-Dataset` (Meta Llama Community License pass-through)
