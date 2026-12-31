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
