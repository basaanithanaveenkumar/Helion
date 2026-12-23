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
  - **`TokenPacker` contract:** `pack(records, output_dir, cache_key, mix_name="default", duplicate_detector=None, contamination_checker=None) -> dict[str, Any]` returns the manifest dict saved at `<output_dir>/<cache_key>/manifest.json`. Uses `uint16` when `tokenizer.vocab_size <= 65536` else `uint32`. Packs `(seq_len + 1)` token windows with `eos_id` separating documents; writes shard `.bin` + `.meta.npy` (`int64` shape `(N, 2)` `[domain_id, num_bytes]`). Manifest keys: `{"cache_key", "mix_name", "tokenizer_hash", "vocab_size", "seq_len", "dtype", "seed", "pad_id", "eos_id", "domain_map", "num_windows", "per_domain_tokens", "per_domain_bytes", "shards", "duplicate_rate", "contamination_rate", "complete"}`. Resumable: if `manifest.json` has `complete=True` and valid shard checksums, returns existing manifest without rewriting shards.
  - **`PackedTokenDataset` contract:** `__getitem__(idx)` returns `{"input_ids": LongTensor(T,), "labels": LongTensor(T,), "loss_mask": FloatTensor(T,), "domain_id": LongTensor(), "num_bytes": LongTensor()}`. `loss_mask` is `0.0` where `labels == pad_id` and `1.0` otherwise (`eos_id` is never masked).
  - **`PretrainLoader` contract:** Deterministic seeded epoch shuffling; `state_dict() -> {"epoch": int, "offset": int, "seed": int}` and `load_state_dict(state)` resume from exact sample offset; tracks `last_wait_seconds: float` and `total_wait_seconds: float`.
  - **`DuplicateDetector` contract:** Exact SHA-256 + 13-gram MinHash-lite (configurable `ngram_size=13`, `num_hashes=32`, `jaccard_threshold=0.8`). `check(text) -> {"is_exact_duplicate", "is_near_duplicate", "is_duplicate"}`; `summary() -> {"total", "exact_duplicates", "near_duplicates", "duplicate_rate"}`.
  - **`ContaminationChecker` contract:** 13-gram overlap against local eval files (`from_files(paths, ngram_size=13)`) or texts. `check(text) -> bool`; `summary() -> {"total", "contaminated", "contamination_rate"}`.
- **M3:** `RMSNorm`, `SinusoidalEncoding`, extended `GroupedQueryAttention` (backwards-compatible `use_qk_norm`, `use_rope`, `logit_softcap`, exposes `attention_logit_max`), `SwiGLU`, `TopKRouter`, `TokenEmbedding`, `DeepSeekMoE`, `DecoderBlock`, `CausalLmHead`, `MtpHead`, `HelionLM`, losses (`CrossEntropyLoss`, `MtpLoss`, `ZLoss`, `MoeBalanceLoss`, `WeightedSum`), model configs (`helion_smoke.yaml`, `helion_proxy_100m.yaml`, `deepseek_v4_pro_moe.yaml`).
  - **Layers contracts:**
    - `RMSNorm` (`LAYERS` `"rms_norm"`): `forward(tokens: Tensor) -> Tensor`, computes RMS in `float32` and casts back to input dtype.
    - `SinusoidalEncoding` (`LAYERS` `"sinusoidal_encoding"`): `forward(tokens: Tensor, position_offset: int = 0) -> Tensor`, adds deterministic sin/cos positional embeddings to `(B, T, D)`.
    - `GroupedQueryAttention` (`LAYERS` `"grouped_query_attention"`): adds optional `use_qk_norm: bool = False`, `use_rope: bool = False`, `max_seq_len: int = 2048`, `rope_base: float = 10000.0`, `logit_softcap: float | None = None`. Output dict keeps `"output"`, `"weights"`, `"query"`, `"key"`, `"value"` and adds `"attention_logit_max"` (scalar tensor = max abs pre-mask attention logit, after softcap if enabled).
    - `SwiGLU` (`LAYERS` `"swiglu"`): `forward(tokens: Tensor) -> Tensor` with `gate -> silu`, `up`, `g * u`, `down`.
    - `TopKRouter` (`LAYERS` `"top_k_router"`): sigmoid affinities + non-gradient `expert_bias` buffer for selection only; `forward(tokens: Tensor) -> dict[str, Tensor]` returning `{"router_logits": (B, T, E), "gates": (B, T, K), "indices": (B, T, K), "expert_load": (E,)}`; `update_bias(load: Tensor, rate: float) -> None` adjusts `expert_bias` under `torch.no_grad()` (`bias += rate * sign(target_load - load)`).
    - `TokenEmbedding` (`LAYERS` `"token_embedding"`): `forward(input_ids: Tensor) -> Tensor` `(B, T) -> (B, T, D)`.
  - **Blocks contracts:**
    - `DeepSeekMoE` (`BLOCKS` `"deepseek_moe"`): routed SwiGLU experts + shared SwiGLU experts; `forward(tokens: Tensor) -> dict[str, Tensor]` returning `{"output": (B, T, D), "router_logits": (B, T, E), "expert_load": (E,), "seq_aux_loss": ()}`. `update_router_bias(load, rate)` delegates to router.
    - `DecoderBlock` (`BLOCKS` `"decoder_block"`): pre-RMSNorm GQA + pre-RMSNorm FFN (`use_moe: bool = False`); `forward(tokens, attention_mask=None) -> dict[str, Tensor]` returning `{"output": (B, T, D), "weights": (B, H, T, T), "attention_logit_max": (), "act_rms": (), "act_max_over_rms": (), "expert_load": (E,) or None, "seq_aux_loss": ()}`.
    - `CausalLmHead` (`BLOCKS` `"causal_lm_head"`): final `RMSNorm` -> `Linear(model_dim, vocab_size, bias=False)` (optional `tie_weight: nn.Parameter | None = None`); `forward(hidden_states) -> Tensor` `(B, T, V)`.
    - `MtpHead` (`BLOCKS` `"mtp_head"`): Meta/Gloeckle parallel heads (`num_offsets: int = 4`, shared final `RMSNorm`, independent linear trunk + unembed per offset); `forward(hidden_states) -> dict[int, Tensor]` mapping offset `1..num_offsets` to `(B, T, V)`.
  - **Model contract:**
    - `HelionLM` (`MODELS` `"helion_lm"`): defaults `positional_encoding="rope"`, `use_qk_norm=True`, `use_mtp_head=False`, `logit_softcap=None`, `first_k_dense_layers=1`. `forward(input_ids, attention_mask=None) -> dict[str, Any]` returning `{"logits": (B, T, V), "mtp_logits": dict[int, Tensor] | None, "aux_losses": {"moe_balance": ()}, "diagnostics": {"attention_logit_max": list[Tensor], "act_rms": list[Tensor], "act_max_over_rms": list[Tensor], "expert_load": list[Tensor], "last_attention_weights": Tensor}}`. Also provides `update_router_biases(expert_loads, rate)`.
  - **Losses contracts (`LOSSES`):**
    - `CrossEntropyLoss` (`"cross_entropy"`): `forward(logits, labels, loss_mask=None) -> dict[str, Tensor]` returning `{"loss": (), "per_token_loss": (B, T)}`.
    - `MtpLoss` (`"mtp_loss"`): `forward(mtp_logits, labels, loss_mask=None) -> dict[str, Tensor]` returning `{"loss": (), "per_offset_loss": dict[int, Tensor]}` (offset `k` aligns `mtp_logits[k][:, :-k]` with `labels[:, k:]`, or `k=1` aligns with `labels` directly: specifically offset `n=1` predicts `labels[:, :]` (t+1), offset `n=2` predicts `labels[:, 1:]` (t+2), ..., offset `n=k` predicts `labels[:, k-1:]` (t+k) aligned with `logits[:, :T-(k-1)]`).
    - `ZLoss` (`"z_loss"`): `coeff * mean(logsumexp(logits, dim=-1)^2)` returning `{"loss": ()}`.
    - `MoeBalanceLoss` (`"moe_balance_loss"`): scales `seq_aux_loss` by `coeff`, returning `{"loss": ()}`.
    - `WeightedSum` (`"weighted_sum"`): weighted sum of named scalar losses returning `{"loss": ()}`.
- **M4:** `Metric` base + quality/diagnostics/performance metrics, `configs/metrics/pretrain.yaml`, `TensorBoardLogger`, `ConsoleLogger`, `log_setup`, `Trainer`, `AdamWBuilder`, `WarmupCosine`, `CheckpointManager`, `TrainConfig`, `Validator`, `TaskEvaluator`, `GradientFlowProbe`, `GradientFlowPlot`, `TrainingCurvesPlot`, `AttentionMapPlot`, CLIs (`train`, `tokenizer`, `run`).
  - **Metrics contracts (`METRICS`):** Every class inherits `Metric` (`update(batch_outputs)`, `compute() -> dict[str, float]`, `reset()`):
    - Quality: `perplexity` (`Perplexity`), `next_token_error_rate` (`NextTokenErrorRate`), `bits_per_byte` (`BitsPerByte`), `domain_loss` (`DomainLoss`), `mtp_offset_loss` (`MtpOffsetLoss`).
    - Diagnostics: `gradient_norm` (`GradientNorm`), `update_to_weight_ratio` (`UpdateToWeightRatio`), `learning_rate` (`LearningRate`), `non_finite_count` (`NonFiniteCount`), `loss_spike` (`LossSpike`), `attention_logit_max` (`AttentionLogitMax`), `activation_stats` (`ActivationStats`), `expert_load` (`ExpertLoad`), `domain_mix` (`DomainMix`).
    - Performance: `throughput` (`Throughput`), `peak_memory` (`PeakMemory`), `data_loader_wait` (`DataLoaderWait`), `tokens_seen` (`TokensSeen`), `estimated_flops` (`EstimatedFlops`), `gpu_utilization` (`GpuUtilization`, background NVML polling thread, no-op without GPU).
    - No FP8/FP4 metrics.
  - **`MetricSuite` contract:** Built from YAML (`configs/metrics/pretrain.yaml`) or list of `{type, log_console, log_tensorboard, every_n_steps, params}`. Unknown metric type raises `UnknownTypeError`. `collect(step) -> tuple[dict[str, float], dict[str, float]]` returns `(console_scalars, tb_scalars)`.
  - **`TrainConfig` contract:** `precision` in `{"bf16", "fp16", "fp32"}` (default `"bf16"`), `save_every_steps: int = 10000`, `best_metrics: dict[str, str]` (default includes `"val/next_token_error_rate": "min"`, `"val/loss": "min"`).
  - **`CheckpointManager` contract:** `save_step(step, state, resolved_config)` writes `step_XXXXXXX.pt`, `latest.pt`, and `resolved_config.yaml`; `update_best(metrics, step, state)` saves `best_<sanitized>.pt` whenever a tracked metric improves (`min` or `max`). `load(path)` restores state dict.
  - **`GradientFlowProbe` contract:** `inspect(model) -> dict[str, Any]` returns `{"param_norms": dict[str, float], "param_abs_means": dict[str, float], "missing_grad_params": list[str], "zero_grad_params": list[str], "is_healthy": bool}`. Raises `GradientFlowError` when `strict=True` and `missing_grad_params` is non-empty.
  - **Visualizers (`VISUALIZERS`):** `gradient_flow_plot`, `training_curves_plot`, `attention_map_plot`, each with `render(..., output_path) -> Path`.
  - **`Trainer` contract:** `train() -> dict[str, Any]` returns `{"final_step": int, "loss_history": list[float], "val_history": list[dict[str, float]], "ckpt_dir": str}`. Supports resuming from `latest.pt` restoring model, optimizer, scheduler, step, RNG, and loader state.
- **M5:** `GcpLauncher` (`src/helion/cloud/gcp/`), `configs/cloud/gcp.yaml`, `cli/cloud.py`.
- **M6:** `AGENTS.md` licensing updates, `docs/blog/*.md` + `index.md`, `CHANGELOG.md`, `README.md`.
