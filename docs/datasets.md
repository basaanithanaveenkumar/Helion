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

*(Template file `configs/data/datasets/example.yaml` is excluded as a reference template.)*

---

## Pretraining Mixtures

### Default Mix (`configs/data/mixes/pretrain.yaml`)
- **Stable stage (`0% → 87.5%`):** `common_corpus` `25%` · `cosmopedia` `20%` · `mixturevitae` `20%` · `stackv2_edu_python` `15%` · `ultradata_code` `10%` · `ultradata_math` `10%`
- **Anneal stage (`87.5% → 100%`):** `common_corpus` `20%` · `cosmopedia` `20%` · `mixturevitae` `15%` · `stackv2_edu_python` `15%` · `ultradata_code` `10%` · `ultradata_math` `8%` · `numinamath_cot` `6%` · `openthoughts3` `6%`
- **Validation (`1%` held-out):** `fineweb_edu` (`english`) · `stackv2_edu_python` (`code`) · `finemath_3plus` (`math`)

### Benchmark Mix (`configs/data/mixes/pretrain_benchmark.yaml`)
- **Stable stage (`0% → 87.5%`):** `fineweb_edu` `70%` · `stackv2_edu_python` `20%` · `finemath_3plus` `10%`
- **Anneal stage (`87.5% → 100%`):** `fineweb_edu_4plus` `52.5%` · `stackv2_edu_python` (`min_chars: 500`) `25%` · `finemath_4plus` `22.5%`
- **Validation (`1%` held-out):** `fineweb_edu` (`english`) · `stackv2_edu_python` (`code`) · `finemath_3plus` (`math`)
