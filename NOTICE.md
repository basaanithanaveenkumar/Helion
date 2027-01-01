# Third-Party Dataset Notices & Attributions

This file records required attributions for permissive commercial-use datasets
registered in Helion (`ODC-By` and `CC-BY-4.0`).

- **FineWeb-Edu (`HuggingFaceFW/fineweb-edu`)** — Licensed under ODC-By 1.0 (derived from Common Crawl; subject to Common Crawl Terms of Use). Attribution: HuggingFaceFW / Penedo et al.
- **FineMath (`HuggingFaceTB/finemath`)** — Licensed under ODC-By 1.0 (derived from Common Crawl; subject to Common Crawl Terms of Use). Attribution: HuggingFaceTB.
- **Common Corpus (`PleIAs/common_corpus`)** — Filtered to Public Domain, CC0, and CC-BY records. Attribution: PleIAs and respective CC-BY source authors.
- **MixtureVitae-v1 (`ontocord/MixtureVitae-v1`)** — Filtered to Tier 1 permissive records (Public Domain / CC0 / CC-BY / MIT / Apache-2.0). Attribution: Ontocord and respective CC-BY contributors.
- **Stack v2 Edu Filtered (`common-pile/stackv2_edu_filtered`)** — Filtered to strictly permissive code licenses (CC0, 0BSD, MIT, Apache-2.0, BSD-2-Clause, BSD-3-Clause, ISC, Unlicense). Attribution: Common Pile / Software Heritage contributors.
- **Cosmopedia (`HuggingFaceTB/cosmopedia`)** — Apache-2.0.
- **UltraData-Code (`openbmb/UltraData-Code`)** — Apache-2.0.
- **UltraData-Math (`openbmb/UltraData-Math`)** — Apache-2.0.
- **NuminaMath-CoT (`AI-MO/NuminaMath-CoT`)** — Apache-2.0.
- **OpenThoughts3-1.2M (`open-thoughts/OpenThoughts3-1.2M`)** — Apache-2.0.

## Curated SFT & Mid-Training Annealing Catalog (`configs/data/datasets/sft/`)

- **CC-BY-4.0 SFT Datasets** — Includes NVIDIA OpenMath/OpenCode/AceReason/Nemotron SFT/Safety/Multilingual/Science/Finance corpora, Alibaba Superior-Reasoning, Nebius SWE-rebench (row-filtered by `license_name`), PleIAs medical-synth, Reasoning Core procedural-pile, Open-Orca/FLAN, and Salesforce xLAM-function-calling-60k (gated). Attribution: respective dataset publishers and upstream permissive contributors.
- **ODC-By 1.0 SFT Datasets** — Includes AllenAI Dolci-Instruct/Think SFT, Dolci-Think-SFT-Python, Dolci-Instruct-SFT-Tool-Use, BigCode self-oss-instruct-sc2-exec-filter-50k, and opt-in (`enabled: false`) Teacher-ToS datasets (`allenai/tulu-3-sft-personas-math`, `allenai/tulu-3-sft-personas-instruction-following`, `allenai/WildChat-1M`). Attribution: AllenAI, BigCode, and respective upstream contributors.
- **OpenMDW-1.1 SFT Datasets** — `nvidia/Nemotron-SFT-Instruction-Following-Chat-v4`. Attribution: NVIDIA Corporation; distributed under OpenMDW-1.1.
- **NVIDIA Open Model / Open Data SFT Datasets** — `nvidia/Nemotron-Cascade-2-SFT-Data` (`nvidia-open-model`) and `nvidia/Nemotron-Pretraining-SFT-v1` (`nvidia-open-data`). Attribution: NVIDIA Corporation; subject to NVIDIA Open Model / Open Data License terms.
- **Mixed-Permissive Row-Filtered Datasets** — `bigcode/commitpackft` (`mixed-permissive`, strictly row-filtered via `license_field: license` against `configs/data/license_policy.yaml`). Attribution: BigCode / Software Heritage permissive-licensed repository authors.

## RL Post-Training Datasets (136-Dataset Catalog)

Required attributions for `CC-BY-4.0` and `ODC-By` datasets, plus the upstream ByteDance notice for `PrimeIntellect/Multi-SWE-RL-Verified` (`cc0`), under `configs/data/datasets/rl/`:

- **#1 `nvidia/Nemotron-RL-math-OpenMathReasoning`** — Licensed under CC-BY-4.0. Attribution: nvidia.
- **#2 `nvidia/Nemotron-RL-math-advanced_calculations`** — Licensed under CC-BY-4.0. Attribution: nvidia.
- **#3 `nvidia/Nemotron-RL-math-stack_overflow`** — Licensed under CC-BY-4.0. Attribution: nvidia.
- **#4 `nvidia/Nemotron-RL-Math-v2`** — Licensed under CC-BY-4.0. Attribution: nvidia.
- **#5 `nvidia/Nemotron-Cascade-RL-Math`** — Licensed under CC-BY-4.0. Attribution: nvidia.
- **#6 `nvidia/AceReason-Math`** — Licensed under CC-BY-4.0. Attribution: nvidia.
- **#25 `nvidia/Nemotron-RL-coding-competitive_coding`** — Licensed under CC-BY-4.0. Attribution: nvidia.
- **#26 `nvidia/Nemotron-RL-Agentic-SWE-Pivot-v1`** — Licensed under CC-BY-4.0. Attribution: nvidia.
- **#27 `nvidia/Nemotron-Cascade-RL-SWE`** — Licensed under CC-BY-4.0. Attribution: nvidia.
- **#30 `open-r1/codeforces`** — Licensed under ODC-By 1.0. Attribution: open-r1.
- **#31 `ByteDance-Seed/Code-Contests-Plus`** — Licensed under CC-BY-4.0. Attribution: ByteDance-Seed.
- **#32 `PrimeIntellect/Scale-SWE-Verified`** — Licensed under CC-BY-4.0. Attribution: PrimeIntellect.
- **#33 `PrimeIntellect/Multi-SWE-RL-Verified`** — Licensed under CC0-1.0 (`cc0`). Upstream ByteDance notice preserved for Multi-SWE-RL-Verified.
- **#39 `nebius/SWE-rebench`** — Licensed under CC-BY-4.0. Attribution: nebius.
- **#40 `nebius/SWE-rebench-V2-PRs`** — Licensed under CC-BY-4.0. Attribution: nebius.
- **#43 `google-research-datasets/mbpp`** — Licensed under CC-BY-4.0. Attribution: google-research-datasets.
- **#44 `nvidia/Nemotron-RL-Agentic-Function-Calling-Pivot-v1`** — Licensed under CC-BY-4.0. Attribution: nvidia.
- **#45 `nvidia/Nemotron-RL-Agentic-Conversational-Tool-Use-Pivot-v1`** — Licensed under CC-BY-4.0. Attribution: nvidia.
- **#46 `nvidia/Nemotron-RL-agent-workplace_assistant`** — Licensed under CC-BY-4.0. Attribution: nvidia.
- **#47 `nvidia/Nemotron-RL-agent-calendar_scheduling`** — Licensed under CC-BY-4.0. Attribution: nvidia.
- **#48 `nvidia/Nemotron-RL-knowledge-web_search-mcqa`** — Licensed under CC-BY-4.0. Attribution: nvidia.
- **#49 `nvidia/Nemotron-RL-knowledge-openqa`** — Licensed under CC-BY-4.0. Attribution: nvidia.
- **#50 `nvidia/Nemotron-RL-knowledge-mcqa`** — Licensed under CC-BY-4.0. Attribution: nvidia.
- **#51 `nvidia/Nemotron-RL-Science-v1`** — Licensed under CC-BY-4.0. Attribution: nvidia.
- **#52 `nvidia/Nemotron-RL-SysBench-v1`** — Licensed under CC-BY-4.0. Attribution: nvidia.
- **#53 `nvidia/Nemotron-RL-Multichallenge-v1`** — Licensed under CC-BY-4.0. Attribution: nvidia.
- **#54 `nvidia/Nemotron-3-Nano-RL-Training-Blend`** — Licensed under CC-BY-4.0. Attribution: nvidia.
- **#55 `nvidia/Nemotron-RL-Super-Training-Blends`** — Licensed under CC-BY-4.0. Attribution: nvidia.
- **#56 `nvidia/Nemotron-RL-Ultra-Training-Blends`** — Licensed under CC-BY-4.0. Attribution: nvidia.
- **#63 `nvidia/Nemotron-RL-instruction_following`** — Licensed under CC-BY-4.0. Attribution: nvidia.
- **#64 `nvidia/Nemotron-RL-instruction_following-structured_outputs`** — Licensed under CC-BY-4.0. Attribution: nvidia.
- **#65 `nvidia/Nemotron-RL-Instruction-Following-Structured-Outputs-v2`** — Licensed under CC-BY-4.0. Attribution: nvidia.
- **#66 `nvidia/Nemotron-RL-Instruction-Following-Calendar-v2`** — Licensed under CC-BY-4.0. Attribution: nvidia.
- **#67 `nvidia/Nemotron-RL-Instruction-Following-MultiTurnChat-v1`** — Licensed under CC-BY-4.0. Attribution: nvidia.
- **#68 `nvidia/Nemotron-RL-Instruction-Following-Adversarial-v1`** — Licensed under CC-BY-4.0. Attribution: nvidia.
- **#69 `nvidia/Nemotron-RL-Instruction-Following-Citation-Formatting-v1`** — Licensed under CC-BY-4.0. Attribution: nvidia.
- **#70 `nvidia/Nemotron-RL-Instruction-Following-Free-Form-Formatting-v1`** — Licensed under CC-BY-4.0. Attribution: nvidia.
- **#71 `nvidia/Nemotron-RL-Identity-Following-v1`** — Licensed under CC-BY-4.0. Attribution: nvidia.
- **#72 `nvidia/Nemotron-RL-CFBench-v1`** — Licensed under CC-BY-4.0. Attribution: nvidia.
- **#73 `nvidia/Nemotron-RL-InverseIFEval-v1`** — Licensed under CC-BY-4.0. Attribution: nvidia.
- **#74 `nvidia/Nemotron-RL-ReasoningGym-v1`** — Licensed under CC-BY-4.0. Attribution: nvidia.
- **#75 `nvidia/Nemotron-RL-litmus-bench-v0.1`** — Licensed under CC-BY-4.0. Attribution: nvidia.
- **#76 `allenai/RLVR-IFeval`** — Licensed under ODC-By 1.0. Attribution: allenai.
- **#77 `allenai/RLVR-GSM-MATH-IF-Mixed-Constraints`** — Licensed under ODC-By 1.0 (normalized from ODC-By / MIT). Attribution: allenai.
- **#78 `allenai/Dolci-Instruct-RL`** — Licensed under ODC-By 1.0. Attribution: allenai.
- **#79 `allenai/Dolci-Think-RL-7B`** — Licensed under ODC-By 1.0. Attribution: allenai.
- **#80 `allenai/Dolci-Think-RL-32B`** — Licensed under ODC-By 1.0. Attribution: allenai.
- **#83 `nvidia/Nemotron-Cascade-RL-RLHF`** — Licensed under CC-BY-4.0. Attribution: nvidia.
- **#109 `allenai/Dolci-Instruct-DPO`** — Licensed under ODC-By 1.0. Attribution: allenai.
- **#110 `allenai/Dolci-Think-DPO-7B`** — Licensed under ODC-By 1.0. Attribution: allenai.
- **#111 `allenai/Dolci-Think-DPO-32B`** — Licensed under ODC-By 1.0. Attribution: allenai.
- **#112 `allenai/olmo-2-1124-7b-preference-mix`** — Licensed under ODC-By 1.0. Attribution: allenai.
- **#113 `nvidia/HelpSteer`** — Licensed under CC-BY-4.0. Attribution: nvidia.
- **#114 `nvidia/HelpSteer2`** — Licensed under CC-BY-4.0. Attribution: nvidia.
- **#115 `nvidia/HelpSteer3`** — Licensed under CC-BY-4.0. Attribution: nvidia.
- **#116 `nvidia/Nemotron-RLHF-GenRM-v1`** — Licensed under CC-BY-4.0. Attribution: nvidia.
- **#117 `nvidia/Nemotron-Cascade-RM-Training`** — Licensed under CC-BY-4.0. Attribution: nvidia.
- **#118 `RLHFlow/Helpsteer-preference-standard`** — Licensed under CC-BY-4.0. Attribution: RLHFlow.
- **#128 `ai4he/llm-judge-teammate-coding`** — Licensed under CC-BY-4.0. Attribution: ai4he.
- **#129 `nvidia/Nemotron-RL-Safety-v1`** — Licensed under CC-BY-4.0. Attribution: nvidia.
- **#130 `nvidia/Nemotron-RL-Agentic-Indirect-Prompt-Injection-v1`** — Licensed under CC-BY-4.0. Attribution: nvidia.
- **#131 `nvidia/Aegis-AI-Content-Safety-Dataset-2.0`** — Licensed under CC-BY-4.0. Attribution: nvidia.
- **#132 `nvidia/Aegis-AI-Content-Safety-Dataset-1.0`** — Licensed under CC-BY-4.0. Attribution: nvidia.
- **#133 `nvidia/Nemotron-Safety-Guard-Dataset-v3`** — Licensed under CC-BY-4.0. Attribution: nvidia.
- **#134 `nvidia/Nemotron-AIQ-Agentic-Safety-Dataset-1.0`** — Licensed under CC-BY-4.0. Attribution: nvidia.
- **#135 `nvidia/Nemotron-Content-Safety-Reasoning-Dataset`** — Licensed under CC-BY-4.0. Attribution: nvidia.
- **#136 `allenai/wildguardmix`** — Licensed under ODC-By 1.0. Attribution: allenai.

## Tulu 3 Extension Datasets (25 New Entries: 8 SFT + 17 Preference/DPO)

- **SFT `allenai/tulu-3-sft-mixture`** — Licensed under ODC-By 1.0 (Teacher-ToS opt-in). Attribution: allenai.
- **SFT `allenai/tulu-3-sft-personas-math-grade`** — Licensed under ODC-By 1.0 (Teacher-ToS opt-in). Attribution: allenai.
- **SFT `allenai/tulu-3-sft-personas-algebra`** — Licensed under ODC-By 1.0 (Teacher-ToS opt-in). Attribution: allenai.
- **SFT `allenai/tulu-3-sft-personas-code`** — Licensed under ODC-By 1.0 (Teacher-ToS opt-in). Attribution: allenai.
- **SFT `allenai/coconot`** — Licensed under ODC-By 1.0. Attribution: allenai.
- **SFT `allenai/wildjailbreak`** — Licensed under ODC-By 1.0 (gated, requires HF token). Attribution: allenai.
- **SFT `allenai/tulu-3-hard-coded-10x`** — Licensed under ODC-By 1.0. Attribution: allenai.
- **SFT `allenai/tulu-3-wildchat-unused`** — Licensed under ODC-By 1.0 (Teacher-ToS opt-in). Attribution: allenai.
- **#137 `allenai/llama-3.1-tulu-3-8b-preference-mixture`** — Licensed under ODC-By 1.0 (Teacher-ToS opt-in). Attribution: allenai.
- **#138 `allenai/llama-3.1-tulu-3-70b-preference-mixture`** — Licensed under ODC-By 1.0 (Teacher-ToS opt-in). Attribution: allenai.
- **#139 `allenai/llama-3.1-tulu-3-405b-preference-mixture`** — Licensed under ODC-By 1.0 (Teacher-ToS opt-in). Attribution: allenai.
- **#140 `allenai/tulu-3-pref-personas-instruction-following`** — Licensed under ODC-By 1.0 (Teacher-ToS opt-in). Attribution: allenai.
- **#141 `allenai/tulu-3-wildchat-ultrafeedback`** — Licensed under ODC-By 1.0 (Teacher-ToS opt-in). Attribution: allenai.
- **#142 `allenai/tulu-3-sft-prompts-ultrafeedback`** — Licensed under ODC-By 1.0 (Teacher-ToS opt-in). Attribution: allenai.
- **#143 `allenai/tulu-3-sft-reused-off-policy`** — Licensed under ODC-By 1.0 (Teacher-ToS opt-in). Attribution: allenai.
- **#144 `allenai/tulu-3-sft-reused-on-policy-8b`** — Licensed under ODC-By 1.0 (Teacher-ToS opt-in). Attribution: allenai.
- **#145 `allenai/tulu-3-wildchat-if-on-policy-8b`** — Licensed under ODC-By 1.0 (Teacher-ToS opt-in). Attribution: allenai.
- **#146 `allenai/tulu-3-IF-augmented-on-policy-8b`** — Licensed under ODC-By 1.0 (Teacher-ToS opt-in). Attribution: allenai.
- **#147 `allenai/tulu-3-wildchat-reused-on-policy-8b`** — Licensed under ODC-By 1.0 (Teacher-ToS opt-in). Attribution: allenai.
- **#148 `allenai/tulu-3-ultrafeedback-cleaned-on-policy-8b`** — Licensed under ODC-By 1.0 (Teacher-ToS opt-in). Attribution: allenai.
- **#149 `allenai/tulu-3-sft-reused-on-policy-70b`** — Licensed under ODC-By 1.0 (Teacher-ToS opt-in). Attribution: allenai.
- **#150 `allenai/tulu-3-wildchat-if-on-policy-70b`** — Licensed under ODC-By 1.0 (Teacher-ToS opt-in). Attribution: allenai.
- **#151 `allenai/tulu-3-IF-augmented-on-policy-70b`** — Licensed under ODC-By 1.0 (Teacher-ToS opt-in). Attribution: allenai.
- **#152 `allenai/tulu-3-wildchat-reused-on-policy-70b`** — Licensed under ODC-By 1.0 (Teacher-ToS opt-in). Attribution: allenai.
- **#153 `allenai/tulu-3-ultrafeedback-cleaned-on-policy-70b`** — Licensed under ODC-By 1.0 (Teacher-ToS opt-in). Attribution: allenai.
