# Changelog

All notable changes to **Helion** are documented here, including brief justifications for key design choices.

## [0.2.0] — 2026-12-23

### Added
- **Looped Transformer Variant (`feat/looped-helion-lm`)**
  - Leaf layers: `L2Norm` (`l2_norm`), `InputInjection` (`add` default, `linear`, `gated`), `LoopStepEmbedding` (zero-init), and opt-in `HaltingGate` (`halting_gate`).
  - `LoopedCore` (`@BLOCKS.register("looped_core")`) with pre/post recurrent `L2Norm` enabled by default (`use_loop_l2_norm: true`), truncated BPTT over the last 4 loops (`truncated_bptt_steps: 4`), and opt-in adaptive halting (`use_adaptive_halting: false`).
  - `LoopedHelionLM` (`@MODELS.register("looped_helion_lm")`): configurable `Prelude (2) -> Core (4x8) -> Coda (2)` = 36 effective / 8 unique layers, RoPE/Sinusoidal PE, DeepSeekMoE, `CausalLmHead` + optional `MtpHead`, and gradient checkpointing.
  - Opt-in `PonderLoss` (`ponder_loss`), `ExpectedLoopDepth` (`expected_loop_depth`), `TrainConfig.{ponder_loss_coeff, ponder_prior_p}` (disabled by default at `0.0`), Section 9 YAML configs (`looped_helion_lm.yaml`, `looped_helion_lm_adaptive.yaml`, `pretrain_looped.yaml`), and blog post `docs/blog/looped_helion_lm.md`.
- **M1 — Tokenization, Special Tokens, Licensing & Data Registry (`8b75f4f`)**
  - Contiguous 256-slot special/reserved block at `[vocab_size - 256, vocab_size - 1]` (enables fast `id >= V - 256` checks and reserves future VLM/omni slots without resizing).
  - Byte-level BPE default (`bpe`) with byte fallback (no `<|unk|>`, no `BOS`, separate `pad` and `eos`, `lstrip=rstrip=normalized=False`), plus optional `SuperBPE` (`super_bpe`).
  - Frozen pre-tokenizer regex with 1-digit splitting (consistent arithmetic) and preserved multi-space indentation (code quality).
  - `HelionTokenizer` prompt-injection-safe encoding (`allow_special=False`), canonical `<|im_start|>{role}\n...` chat rendering, and `SftLossMask` (assistant + `<think>`/`</think>`/`<tool_call>`/`</tool_call>` + closing `<|im_end|>` in loss; system/user/prompt-header/`<tool_response>`/pad masked to `-100`).
  - 3-stage tokenizer study tooling (`TokenizerComparison`, `ProxySelection`) and YAML configs (`stage1_study.yaml`, `proxy_study.yaml`, `final.yaml`).
  - Strict commercial `LicensePolicy` + per-file `LicenseFilter`, dataset registry (`hf_text`, `local_text`), 13 registered dataset YAMLs, `MixtureSampler`, `pretrain.yaml` (default zero-caveat commercial mix), `pretrain_benchmark.yaml` (two-stage stable/anneal benchmark mix), and `NOTICE.md`.
- **M2 — Offline Token Packing & Resumable DataLoader (`22900e1`)**
  - Resumable `TokenPacker` (`uint16` for `V <= 65536` else `uint32`, `.bin` + `.meta.npy` `[domain_id, num_bytes]`, `manifest.json` reuse).
  - Memmap `PackedTokenDataset`, deterministic resumable `PretrainLoader` (tracks wait time), `DuplicateDetector` (SHA-256 + 13-gram MinHash-lite), and `ContaminationChecker` (13-gram overlap).
- **M3 — HelionLM Architecture, DeepSeekMoE, Heads & Losses (`17b40e4`)**
  - `RMSNorm` (`float32` accumulation), `SinusoidalEncoding` (pedagogical option), extended `GroupedQueryAttention` (`use_qk_norm`, `use_rope`, optional `logit_softcap`), `SwiGLU`, `TopKRouter` (sigmoid + non-gradient `expert_bias`), and `TokenEmbedding`.
  - `DeepSeekMoE` (routed + shared experts, aux-loss-free bias balancing + optional sequence auxiliary loss), `DecoderBlock`, default `CausalLmHead`, optional Meta-style parallel `MtpHead` (offsets `1..4`), and `HelionLM` (`helion_smoke.yaml`, `helion_proxy_100m.yaml`, `deepseek_v4_pro_moe.yaml`).
  - Registered losses: `CrossEntropyLoss`, `MtpLoss`, `ZLoss` (default off), `MoeBalanceLoss`, and `WeightedSum`.
- **M4 — Lean Training Loop, Metrics, TensorBoard, Probes & CLIs (`a7e1dc6`)**
  - 20 registered metrics in `METRICS` (quality, diagnostics, performance; no FP8/FP4), background NVML `GpuUtilization` daemon polling, and config-driven `MetricSuite` (`configs/metrics/pretrain.yaml`).
  - `configure_logging` (`<ckpt_dir>/train.log`), `ConsoleLogger`, `TensorBoardLogger`.
  - `TrainConfig` (`bf16` default, `save_every_steps=10000`, `best_metrics`), `AdamWBuilder`, fraction-based `WarmupCosine`, atomic `CheckpointManager` (`weights_only=True`-safe RNG state), `StepRunner` (full micro-batch metric aggregation), and `Trainer`.
  - `Validator` (with per-eval loader reset), optional `TaskEvaluator` (`lm-eval`), `GradientFlowProbe` (strict graph-integrity checks), and 3 registered visualizers (`gradient_flow_plot`, `training_curves_plot`, `attention_map_plot`).
  - CLI entry points: `helion-train`, `helion-tokenizer`, `helion-run`.
- **M5 — Google Cloud GPU Launcher (`2904e11`)**
  - `GcpConfig`, `GcloudRunner` (`--dry-run` safe), `GcsSync`, registered `GcpLauncher` (`LAUNCHERS` `"gcp"`) with re-entrancy-safe `SIGINT`/`SIGTERM` sync-before-stop trap and abort-on-sync-failure safety, `configs/cloud/gcp.yaml`, and `helion-cloud` CLI.
- **M6 — Documentation & Agent Licensing Policy**
  - Added mandatory commercial permissive data & library licensing rules to `AGENTS.md` (symlinked as `GEMINI.md`).
  - Added beginner-friendly blog series under `docs/blog/` + `docs/blog/index.md` with measured Stage 1 tokenizer and RTX 3060 smoke numbers, updated `README.md`, and created `CHANGELOG.md`.

### Changed
- `Validator.evaluate` refactored to stay under the 40-line modularity limit.
- `helion-tokenizer study` enforces disjoint train/held-out splits (raising `ConfigSchemaError` on `< 2` texts without explicit `held_out_by_domain`).
- `GcpLauncher` uses `shlex.quote`/`shlex.join` and streams remote SSH training output (`capture_output=False`).

## [0.1.0] — Attention Layers (`cec67de`)
- Added registered `RotaryEmbedding`, `GroupedQueryAttention`, `MultiHeadLatentAttention`, and `SlidingWindowAttention` layers, unit/held-out tests, and `docs/blog/attention_layers.md`.
