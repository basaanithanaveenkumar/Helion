# Helion LLM Pretraining Stack Specification

## 1. What is it?
A production-grade, modular, registry-driven LLM pretraining stack in `helion`:
- Byte-level BPE (default) and optional SuperBPE tokenizers with a contiguous 256-slot special/reserved token block at the tail of the vocabulary, SFT loss-masking, and 3-stage tokenizer study tooling.
- Strict commercial permissive-license policy gate (`configs/data/license_policy.yaml`), HF/local dataset registry, weighted two-stage mixture sampler, offline resumable token packer, memmap dataset, resumable DataLoader, and dedup/contamination checks.
- Pre-RMSNorm + QK-Norm + Final RMSNorm Transformer (`HelionLM`) with GQA (optional RoPE / Sinusoidal PE and optional logit soft-capping), DeepSeekMoE (routed + shared experts with aux-loss-free bias balancing + sequence auxiliary loss), default `CausalLmHead`, optional Meta-style parallel `MtpHead`, and optional `ZLoss`.
- Lean mixed-precision (`bf16` default / `fp16` / `fp32`, no FP8/FP4) `Trainer` with config-driven `METRICS` (console + TensorBoard), checkpointing (`save_every_steps`, best per metric), NVML background GPU utilization logging, gradient-flow graph-integrity probe, matplotlib diagnostic plots, and optional `lm-eval` checkpoint runner.
- Google Cloud Compute Engine (`gcloud` CLI) launcher under `src/helion/cloud/` (deviation from base folder list explicitly requested by the user; Colab is out of scope).

## 2. Who is it for?
ML engineers and researchers training and evaluating open commercial Helion LLMs locally (RTX 3060 smoke tests) and on Google Cloud GPUs.

## 3. What is it not?
- No DFlash / FlashAttention git submodules or `third_party/` adapters (explicitly dropped by user).
- No FP8 or FP4 quantization training or FP8/FP4 metrics.
- No Colab launcher scripts.
- No full multi-billion-token Stage 2/3 pretraining execution locally (Stage 2/3 ship as launch-ready configs; Stage 1 tokenizer study and tiny ~20M RTX 3060 smoke run execute locally).

## 4. What does done look like?
- All visible mirrored unit/integration tests and held-out tests pass (`pytest -q`), `ruff check src tests` passes, `mypy src` passes.
- Tokenizer Stage 1 study (`16k, 32k, 64k, 128k`) executes and writes `outputs/tokenizer_study/report.json`, `report.md`, and plot.
- Special-token audits pass: literal `"<|im_start|>"` in user text never maps to a special ID; specials occupy exact IDs `[V-256, V-1]`; `pad != eos` and EOS is never masked; SFT mask covers assistant content + `<think>`/`</think>`/`<tool_call>`/`</tool_call>` + closing `<|im_end|>` and masks system/user/prompt-header/`<tool_response>`/pad.
- Smoke training (`helion-train --config configs/training/smoke.yaml`) runs on RTX 3060 in `bf16`, loss decreases, `train.log` and TensorBoard events exist, gradient-flow PNG is saved, `best_*.pt` and `latest.pt` exist, and resume continues step count.
- `helion-cloud launch --dry-run` prints valid `gcloud` commands.
- Blogs under `docs/blog/` (indexed by `docs/blog/index.md`), `CHANGELOG.md`, `NOTICE.md`, `README.md`, and updated `AGENTS.md` (with data-licensing and permissive-library rules).
- Independent review agent signs off with 0 blocker and 0 major findings.

## 5. Milestones & Contracts
- **M1:** Special tokens, frozen pretokenizer regex (1-digit split, preserved multi-space indentation), `BpeTrainer`, `SuperBpeTrainer` (+ `MergeContinuation`), `HelionTokenizer`, `SftLossMask`, `TokenizerComparison`, `ProxySelection`, `LicensePolicy`, `LicenseFilter`, `HfTextDataset`, `FakeTextDataset` (`local_text`), `MixtureSampler`, dataset & mix YAMLs, `NOTICE.md`.
  - **`ProxySelection` contract:** Input entries have `"vocab_size": int`, `"bpb": float`, optional `"embedding_share": float`. Empty input raises `ValueError`. `select_stage2_finalists` returns `{"winner", "ranked", "near_tie_promoted", "embedding_share_warnings"}`. `select_stage3_winner` returns `{"winner", "reason", "within_seed_noise"}`.
  - **`TokenizerComparison.run` contract:** Writes `report.json`, `report.md`, and `tokenizer_comparison.png` to `output_dir`. Returned dict / `report.json` has `{"tokenizer_type", "seed", "results", "kept_vocab_sizes", "dropped_vocab_sizes"}`; each entry in `results` has `{"vocab_size", "bytes_per_token", "bytes_per_token_by_domain", "rare_token_fraction", "embedding_param_overhead_pct", "unfilled_slots", "kept", "drop_reason"}`.
  - **`HelionTokenizer.render_chat` contract:** Each message renders as `<|im_start|>{role}\n{content}<|im_end|>\n`. If `add_generation_prompt=True`: emits `<|im_start|>assistant\n` when `enable_thinking=True`, and `<|im_start|>assistant\n<think>\n</think>\n` when `enable_thinking=False`.
  - **`SftLossMask.encode_conversation` contract:** When `max_length is not None`, truncates if longer and right-pads to `max_length` with `pad_id` in `input_ids` and `-100` in `labels` if shorter. Supports both `{"role": "tool", "content": "..."}` and inline `<tool_response>...</tool_response>` blocks; both are masked to `-100` including wrapper tags.
- **M2:** `TokenPacker` (resumable uint16/uint32 shards + manifest), `PackedTokenDataset` (memmap), `PretrainLoader` (deterministic resumable + wait time), `DuplicateDetector`, `ContaminationChecker`.
- **M3:** `RMSNorm`, `SinusoidalEncoding`, extended `GroupedQueryAttention` (backwards-compatible `use_qk_norm`, `use_rope`, `logit_softcap`, exposes `attention_logit_max`), `SwiGLU`, `TopKRouter`, `TokenEmbedding`, `DeepSeekMoE`, `DecoderBlock`, `CausalLmHead`, `MtpHead`, `HelionLM`, losses (`CrossEntropyLoss`, `MtpLoss`, `ZLoss`, `MoeBalanceLoss`, `WeightedSum`), model configs (`helion_smoke.yaml`, `helion_proxy_100m.yaml`, `deepseek_v4_pro_moe.yaml`).
- **M4:** `Metric` base + quality/diagnostics/performance metrics, `configs/metrics/pretrain.yaml`, `TensorBoardLogger`, `ConsoleLogger`, `log_setup`, `Trainer`, `AdamWBuilder`, `WarmupCosine`, `CheckpointManager`, `TrainConfig`, `Validator`, `TaskEvaluator`, `GradientFlowProbe`, `GradientFlowPlot`, `TrainingCurvesPlot`, `AttentionMapPlot`, CLIs (`train`, `tokenizer`, `run`).
- **M5:** `GcpLauncher` (`src/helion/cloud/gcp/`), `configs/cloud/gcp.yaml`, `cli/cloud.py`.
- **M6:** `AGENTS.md` licensing updates, `docs/blog/*.md` + `index.md`, `CHANGELOG.md`, `README.md`.
