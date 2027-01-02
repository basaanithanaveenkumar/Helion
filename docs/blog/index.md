# Helion Engineering Blog

Plain-language posts explaining every major Helion subsystem from scratch, with design justifications, Mermaid/Nano Banana diagrams, and real measured numbers.

> **Live Project Page:** [basaanithanaveenkumar.github.io/Helion](https://basaanithanaveenkumar.github.io/Helion/) — synced automatically from `docs/blog/` via `scripts/build_project_page.py` and `.github/workflows/pages.yml` using the fixed **Helion Solar** editorial style (`#fbf9f5` paper, `#141926` ink, `#d97706` solar amber, `#0f766e` teal).

![Helion ELR Architecture](assets/helion_elr_architecture.jpg)
![Helion End-to-End Pretraining Pipeline](assets/helion_pretrain_pipeline.jpg)
![Helion 5B & 70B Weighted Pretraining Mix](assets/helion_data_mix_5b_70b.jpg)

## Posts

1. **[Efficient Attention in Helion: GQA, MLA, and Sliding Window Attention](attention_layers.md)**
   Compares MHA, GQA, MLA, and SWA with CPU KV-state and latency measurements (`GQA`: 4× smaller KV state; `MLA`: 7.1× smaller KV state).
2. **[Byte-Level BPE, SuperBPE, and Helion's 256-Slot Special Token Layout](tokenizer_and_special_tokens.md)**
   Covers byte fallback, the tail special-token block, prompt-injection safety, SFT loss masking, and Stage 1 (`16k–128k`) CPU measurements.
3. **[Permissive Data Licensing, Offline Packing, and Contamination Checks](permissive_data_licensing.md)**
   Explains commercial license gating, default vs two-stage benchmark mixes, resumable `uint16` memmap packing, and 13-gram dedup/contamination checks.
4. **[Helion Architecture: Pre-RMSNorm, QK-Norm, RoPE, DeepSeekMoE, and Heads](helion_architecture_and_moe.md)**
   Walks through normalization, RoPE vs sinusoidal PE, auxiliary-loss-free DeepSeekMoE (`16/2/1` to `384/6/1`), default LM vs parallel MTP heads, and activation-blowup guards.
5. **[Lean bf16 Training, Config-Driven Metrics, Gradient Probes, and GCP Launch](training_metrics_and_gcp.md)**
   Presents RTX 3060 `bf16` smoke/resume measurements, the 20-metric config-driven suite, NVML polling, gradient-flow probes, checkpointing, and sync-before-stop GCP launches.
6. **[Section 9 Config-Driven Nodes, Muon Optimizer, Gradient Checkpointing, and Colab CLI](section9_muon_and_colab.md)**
   Covers `PortSpec` forward-hook contracts, all 11 `NodeError` checks, `Muon` + `AdamW`, activation checkpointing, and `helion-colab` with Drive mount & download.
7. **[Looped Transformers in Helion: Prelude, Recurrent Core, L2 Norms, and Opt-In Adaptive Halting](looped_helion_lm.md)**
   Introduces `LoopedHelionLM` (`2 + 4x8 + 2`, parameter-free `add` injection, pre/post `L2Norm`, truncated BPTT=4, opt-in adaptive halting) with measured RTX 3060 `bf16` comparison numbers.
8. **[Designing & Freezing Helion's 64k Byte-Level Tekken Tokenizer](helion_tokenizer_design.md)**
   Explains switching to the Mistral Tekken regex, pinning manifests, no NFKC normalization, 15 GB (5 GB × 3) training, held-out results (`4.71` EN / `3.98` Code / `3.57` Math B/tok; `99.64%` vocab used), tail inspection, and honest limits.
9. **[Fitting 8K-Context `helion_1b` Pretraining on a 12 GB RTX 3060](fitting_8k_pretrain_on_12gb.md)**
   Walks through cutting transient 8K VRAM spikes from `4.00 GiB` (eager attention) to `2.00 GiB` (unchunked CE) to `256.00 MiB` (chunked `fp32` CE), optional fused-kernel `weights` ports, gradient checkpointing, and the remaining `fp32` master-weight/optimizer budget.
10. **[Bounded Rolling Token Cache & Pi-Co (512M) Token Budget](rolling_token_cache_and_pico_tokens.md)**
    Explains `RollingManifest`, `RollingProducer`, and `RollingTokenDataset` (`budget_gb`, SHA-256 `manifest.jsonl`, evict-after-checkpoint safety, `stall_s`), plus the updated `20,000`-step (`1.31B` token) Pi-Co ablation schedule and Chinchilla reference.
11. **[Fill-in-the-Middle (FIM) Code Formatting in Helion](fill_in_the_middle_fim.md)**
    Covers `FimFormatter` (`@PROCESSORS.register("fim_formatter")`), standard PSM/SPM sentinel ordering (`<|fim_prefix|>`, `<|fim_suffix|>`, `<|fim_middle|>`), deterministic seeding, and character-level limits.
12. **[Soft Orthogonality Regularization in Helion](orthogonality_loss_regularizer.md)**
    Explains `OrthogonalityLoss` (`coeff * mean((G - I)^2)`), choosing the smaller `float32` Gram matrix (`W @ W.T` vs `W.T @ W`), opt-in default (`coeff=0.0`), and worked $2 \times 2$ example.
13. **[Reference Loss Weighting and Valid-Token Averaging in Helion](loss_weighting_and_valid_token_averaging.md)**
    Documents `L = 1.0 × L_CE + Σ λᵢ × L_aux,i`, the reference starting weights (MTP `0.3`, Z-loss `1e-4`, router z-loss `0.001`, MoE balance `0.01`), config updates, and exact valid-token gradient-accumulation weighting in `StepRunner`.
14. **[BF16 + 8-bit AdamW: Shrinking Optimizer State 4× with Blockwise `int8`](bf16_adamw_8bit.md)**
    Covers `helion_800m_bf16_adamw8bit.yaml`, `AdamW8Bit`, symmetric blockwise `int8` quantization (`block_size=256`, `2 B/param` vs `8 B/param`), a 4-element worked example, and the `helion_800m` (`827M` params) memory table.
15. **[Pure BF16 Low-Memory Training: Kahan Summation + 8-bit AdamW](pure_bf16_kahan_8bit.md)**
    Explains why `1.0 + 0.001 == 1.0` in `bfloat16`, how the Kahan `comp` residual buffer preserves tiny updates, `load_state_dict` `float32` scale preservation, and the honest tradeoff vs `fp32` master weights (`helion_800m_pure_bf16_kahan_8bit.yaml`).
16. **[FP8 Standard Training with Transformer Engine Delayed Scaling](fp8_training_standard.md)**
    Documents `helion_800m_fp8.yaml`, `Fp8Context` (`delayed_scaling` / `block_scaling` / `current_scaling`), the fail-fast `SM89+` `RuntimeError` guard on RTX 3060 (`SM86`), and the pending per-module FP8 exclusion wiring (`embed`, `lm_head`, norms, MoE routers).
17. **[BF16 + 8-bit Muon: Quantized Momentum + 8-bit Auxiliary AdamW](bf16_muon_8bit.md)**
    Covers `helion_800m_bf16_muon8bit.yaml` and `Muon8Bit` inspired by `bitsandbytes` issue #1973 (`13.63 GB` vs `23.73 GB` allocated, `−43%`, `−26%` peak on `Qwen3-4B-Base` `bf16`), Newton-Schulz orthogonalization, and local MIT packages `ext_pkgs/bitsandbytes` and `thirdparty/grokfast`.
18. **[Benchmarking Helion's 60 GB SuperBPE-64k Tokenizer](super_bpe_64k_benchmark.md)**
    Documents the 60 GB (`20 GB × 3`) tokenizer comparison (`super_bpe_64k_60gb`: `5.4332` EN / `4.2696` Code / `3.9534` Math B/tok; `+15.6% / +9.0% / +12.7%` vs 15 GB baseline), the 256 reserved special tokens, freezing under `artifacts/tokenizer/super_bpe_64k/`, and the `tekken_64k_60gb` code regression.
19. **[4,000-Step Optimizer & Precision Ablation on `helion_800m`](ablation_4000_results.md)**
    Side-by-side RTX 3060 `12 GB` results for `pure_bf16_kahan_8bit` (`val/loss=7.0658`, `2,067 tok/s`), `bf16_adamw8bit` (`7.0833`, `10,216 MB`), `bf16_muon8bit` (`8,490 MB`, `train/loss_ce=3.1872`), and `bf16_grokfast` (`OOM` at step 0).
20. **[Alternating Mixed-Depth Looping (`k = 1..4`) and Faster Convergence in Helion](elr_mixed_depth_loop_schedule.md)**
    Walks through the 500-step alternating `k = 1` vs `k ∈ {1..4}` loop schedule, `100`-step phase re-warmup (`0.1× → 1.0×`), `inv_sqrt_k` depth LR scaling, `truncated_bptt_steps = 2`, and concrete throughput/convergence levers for `helion_800m_elr_looped`.
21. **[Why Our Tied-Embedding Model Started at Loss 1,939 (and the 1-Line Fix)](tied_embedding_init_fix.md)**
    Diagnoses PyTorch's `nn.Embedding` `N(0, 1)` default blowing up tied `lm_head` logits (`loss = 1,938.97`, `ppl = 5.18e+21`) and shows the 1-line `std = 0.02` fix dropping initial loss to **`11.5467`** (`logit_std = 0.9038`, `grad_norm = 6.68`).
22. **[Progressive Layer-by-Layer Training in Helion](progressive_layer_training.md)**
    Adds opt-in bottom-up atomic whole-block scheduling (`ProgressiveLayerScheduler` / `ProgressiveLayerConfig`), `auto`/`macro`/`layer` granularity, sparse upper-block sampling, tied-embedding safety, and checkpoint resume (not yet benchmarked in a full run).
23. **[Running Helion Training on Race Engineering GPU Pods (`helion-race`)](race_engineering_cloud_launcher.md)**
    Covers `RaceConfig`, `RaceCliRunner`, `RaceLauncher` (`@LAUNCHERS.register("race")`), dynamic SSH port parsing, sync-before-pause safety, and the full step-by-step `helion-race` guide.
24. **[WSD Curriculum, `batch=1` Interleaving, Stability Safeguards & ABF vs YaRN](wsd_curriculum_and_stability.md)**
    Adds `WsdSchedule` (`minus_sqrt`/`linear`/`cosine`) + `pre_decay.pt`, `batch=1`-safe interleaved streaming mixes (`wsd_phase1_stable`, `wsd_phase2_cooldown`), `RepeatedNgramFilter`, `DocumentMask`, `wsd_micro_anneal.yaml`, and explicit `RopeScaling` (ABF vs YaRN).
25. **[Guaranteeing `k = 1` in Every Optimizer Step for Looped Pretraining](guaranteed_k1_per_optimizer_step.md)**
    Explains the rotating microbatch `k = 1` override quota (`grad_accum_steps × mixed_depth_k1_override_fraction >= 1.0`), updates 29 mixed-depth pretrain configs while leaving `k1`/`k4` untouched, lowers default checkpointing to `2000` steps, and adds `third_party/mixture_of_recursions`.
25. **[Stratified WSD Data Mixing in Helion: Pure Sequences, Token-Deficit Scheduling & Zero-Overlap Annealing](stratified_wsd_data_mixing.md)**
    Explains **Why / What / How / Design Principles** behind Helion's default `45/40/15` Phase 1 (8 sets) → `38/32/30` disjoint Phase 2 annealing (9 sets), cumulative token-deficit scheduling, committed resume snapshots, and honest limits.
26. **[Tiled Linear Cross-Entropy & Fused z-loss: Saving ~16–24 GiB VRAM Without Losing Math](tiled_linear_cross_entropy.md)**
    Explains `FusedLinearCrossEntropy` (Apple `cut-cross-entropy` `Apache-2.0` CUDA fast path + pure-PyTorch checkpoint-tiled fallback), exact `CE + z_loss` from one `logsumexp`, worked example, comparison against `liger-kernel` (`BSD-2-Clause`), and honest limits.
27. **[ELR Phase-Marker Loop Scheduling, Exact Paper Defaults & Partial-Init Warmup](elr_phase_schedule_and_partial_init.md)**
    Documents enabling `entry_shift: true`, switching `loop1_scale` default to `1.0` (`z₁ = 2·h_in`), `mixed_depth_mode: phase_marker` (`k=1` in Phase 1 → `k=1..4` with `10%` `k=1` override after `phase1.done`), and `PartialCheckpointLoader` + `NewParamWarmupScheduler`.
28. **[Crash-Proof Resuming, Organized Runs & Dory2.0 RLVR Building Blocks](hf_auto_resume_dataloader_and_rlvr.md)**
    Covers `dataloader_state.json` sidecar persistence, `--resume-from-hf` auto-pulling, timestamped single-folder TensorBoard continuation (`_latest_<timestamp>` + `purge_step`), `outputs/runs/pretrain/` layout, Colab A100 FA2 notebook + `uv.lock`, and the new `src/helion/rl/` GRPO package.
29. **[Symmetric 15+30+15 `G/W/L` Architecture & Honest ELR/Koi-4B Audit](symmetric_gwl_architecture_and_elr_audit.md)**
    Explains **Why / What / How & Design Principles** behind the palindrome `15+30+15` `G/W/L` attention layout across `helion_7b/` (dense + MoE 17E) and `helion_8b/dense*`, verifies `0/30/15` `ElrSublayerModulator` counts and end-to-end ELR/Adaptive-Delta gradients on CPU, and audits what Koi-4B features are followed vs still open across `700m`, `7b`, and `8b`.
30. **[Fused `gate_up` SwiGLU, Fused `QKV`, RTX PRO 6000 FP8 & Short `k = 1` Warmup](fused_projections_fp8_and_delayed_elr.md)**
    Explains FP8-independent `gate_up` + Triton `FusedSiLUMul` and `qkv_projection` across all 60 model YAMLs (`434 → 266` GEMMs on 7B, `0.000e+00` fwd/dw diff), fixes `StepRunner` `k = 1` warmup and `TorchTitanFp8Preparer` compile order, sets `8k`/`20k` warmup defaults, and adds the RTX PRO 6000 Blackwell FP8 config.
31. **[FP8 Training in Helion: TorchTitan Dynamic Scaling, RTX PRO 6000 & Stability Diagnostics](fp8_training_torchtitan_rtx6000.md)**
    Covers dynamic `rowwise` FP8 E4M3 quantization (with worked example), why `muon_8bit` stays default on 96 GB (`~61.8 GB` vs `~84.4 GB` static), `Fp8Diagnostics` startup audit & 20-step stability checks, one-command launch scripts, and the SM120 Triton JIT annotation fix.
32. **[Debugging a Live 7B FP8 Divergence: WSD LR Clobbering, Zero Warmup & Whole-Stage Gradient Death](fp8_muon_lr_scale_warmup_debugging.md)**
    Traces why steps 1–8 of 7B FP8 pretraining diverged (`loss` `11.23 → 55.68`, `zero_g` `0.248 → 0.752`) to two `WsdSchedule` bugs rather than FP8 or `muon_8bit`, walks through worked math and exact before/after code snippets (PR #122), and confirms clean fresh-run steps 7–20 (`50:1` LR, `loss 11.29 → 11.06`, `zero_g = 0.00`, `2,972 tok/s`).
33. **[Keeping the GPU Fed: Parallel Rolling Prefetch, Batch Rust Tokenization & Cached Shards](fast_rolling_data_pipeline_and_batch_tokenization.md)**
    Walks through `HelionTokenizer.encode_batch()` (`3.32×`, `5.50M` vs `1.66M tok/s` bit-exact), `PrefetchDocQueue` (`3.76×` across 4 delayed sources), vectorized rolling shard production, thread-safe `bisect` manifest caching (`1` read vs `10+`), async H2D copies, and `wait=Xs` telemetry (PR #124).
34. **[Pushing 7B FP8 Single-GPU Throughput: Fused Muon8Bit, Single-Level Checkpointing & MXFP8](7b_fp8_single_gpu_throughput_muon8bit_ckpt_mxfp8.md)**
    Covers `Muon8BitKernels` (0 warmup recompiles), `311` compiled standalone leaves, deferred microbatch syncs, single-level `SegmentCheckpointer` (`max_depth=1`, `max_grad_diff=0.00e+00`), post-step-1 `PortValidator` hook detachment, Blackwell native `mxfp8` with safe `rowwise` fallback, hardlinked `34.8 GB` checkpoints, TF32, `10k` `k=1` warmup, and honest 1× RTX PRO 6000 tokens/day physics (PRs #125–#126).
35. **[Dynamic Loop-Depth (`k`) Loss Weighting in Helion](dynamic_loop_depth_loss_weighting.md)**
    Adds opt-in (`enabled: false`) per-microbatch loss weighting across 4 modes (`proportional` `k=1->1.0..k=8->1.8`, `linear_offset`, `endpoint`, `custom_map`), token-weighted normalization, `scale_aux_losses`, unscaled CE/PPL/BPB metrics, TensorBoard telemetry, and verified Helion Solar Nano Banana diagram.
36. **[How We Pushed Helion 7B FP8 from 2,965 to 4,160 tok/s on a Single RTX PRO 6000](fp8_7b_rtx6000_speedup_deep_dive.md)**
    Narrative engineering deep dive with verbatim code snippets from `backup/fp8_training_7b_rtx6000pro` (`PrefetchDocQueue`, Triton `FusedSiLUMul`, `TorchTitanFp8Preparer`, `CompileTargets`, `SegmentCheckpointer`, `GraphModule.detach_port_hooks`, `Muon8BitKernels`, hardlinked `CheckpointManager`), live RTX PRO 6000 Blackwell measurements (`+40.3%`, `-14.2 GiB VRAM`, `wait=0.00s`, `loss 11.32 -> 9.41`), and verified Nano Banana infographic.
37. **[Variant A: Unrolled Chained DeepSeek-V3 MTP on Helion 7B (1L/Stage, `FFN = 8192`, `t+2..t+6`)](deepseek_mtp_unrolled_chained_7b.md)**
    Opt-in (`mtp: null` default) 5-stage full-width DeepSeek MTP extension (`+597,766,400` params, `+8.81%`, `1,008 / 1,008` base keys preserved, `25` FP8 linears, `FusedMtpLoss`, zero-sync `MtpQualityMetric`, 2-phase warmup) with production Nano Banana diagrams.
38. **[Variant B: Looped Shared-Block DeepSeek-V3 MTP on Helion 7B (`2L`/Stage, `k = 2..5`)](deepseek_mtp_looped_shared_7b.md)**
    Opt-in (`mtp: null` default) 1 shared 2-layer `FFN = 8192` DeepSeek MTP extension (`+220,250,624` params, `+3.25%` constant, `1,008 / 1,008` base keys preserved, `0.5*(state+base)` anchor blend + zero-init `offset_embed`/`loop_embed`, `28` layer / `14` block passes) with production Nano Banana diagrams.
39. **[Variant C: ELR-Conditioned DeepSeek-V3 MTP on Helion 7B (`elr_looped` Default & `elr_chained`)](deepseek_mtp_elr_conditioned_7b.md)**
    Adapts `LoopConditioner`, `EntryModulation`, `LoopConditionedSublayer`, and `AdaptiveDeltaUpdate` directly into MTP (`elr_looped` default MTP: `+248,946,688`, `+3.67%`, `9` FP8 / `31` kept; `elr_chained`: `+648,104,704`, `+9.55%`, `25` FP8 / `64` kept) with `1,008 / 1,008` base key parity and production Nano Banana diagrams.
40. **[MiLe Loss in Helion: Entropy-Weighted Pretraining for NTP & MTP + Dynamic-`k` Composition](mile_loss_entropy_weighted_pretraining.md)**
    Adds opt-in (`mile_loss.enabled: false`) entropy-weighted MiLe Loss (`arXiv:2310.19531v8`) in both logit and checkpoint-tiled linear forms (`~256 MiB` tile), independent NTP/MTP toggles and gammas, dynamic-`k` scaling across NTP & MTP (`scale_mtp_loss: true`, no double-scaling), unscaled CE/PPL/BPB metrics, `0` checkpoint key changes, and verified Nano Banana diagram.
41. **[Variant D: ELR-Conditioned Looped MoE DeepSeek-V3 MTP (`elr_looped_moe`, Preset A)](deepseek_mtp_elr_looped_moe_7b.md)**
    Implemented & CPU-verified design combining SOTA sinusoidal+MLP concat offset fusion (`6656 → 3072`, zero-init `cond_proj` into `LoopConditioner`) with a shared `2L` `DeepSeekMoE` (`1+8`, `top_k=2`, `H=1024`) looped `k=[2,3,4,5]` (`+269.9M` / `+3.98%`, `117` new keys, `2.66×` lower active FFN params/pass, `59` FP8 / `36` BF16 kept), fresh-pod `StageInitLoader`, `fp8_7B_looped_mtp_elr_moe_continue.sh`, and verified Nano Banana diagram.
42. **[Helion 2 Looped Blocks Architecture: Two ELR Cores Separated by One GQA Bridge](two_looped_blocks_architecture.md)**
    Adds 48 model YAMLs and 49 pretrain YAMLs across all six tiers (`700M..8B`, dense & `moe_e17`, `k=1..4/5/6/8`) splitting `core` into `core_first -> bridge_gqa (1L unlooped GQA) -> core_second`, with backward-compatible multi-core support in `TorchTitanFp8Preparer` and `ProgressiveLayerScheduler` (CPU-validated only; no 7B GPU run yet).
43. **[130 Curated Commercial-Permissive SFT & Mid-Training Annealing Datasets](sft_130_datasets_commercial_pipeline.md)**
    Registers 130 SFT datasets (`100` clean, `18` filter_rows, `2` gated, `10` teacher_tos opt-in) across 6 categories, adds `ChatMessageFormatter` (`<|im_start|>`/`<|im_end|>`, `<think>` preserved), updates `LicensePolicy`/`NOTICE.md`, and ships `sft_commercial_clean.yaml` and `midtrain_annealing_sft.yaml`.
44. **[136 Commercial-Permissive RL Datasets & Decoupled Streaming Pipeline](rl_136_datasets_commercial_pipeline.md)**
    Registers 136 Parquet/JSONL RL datasets under `configs/data/datasets/rl/` (`106` `clean`, `14` `filter_rows`, `3` `gated`, `13` `teacher_tos` disabled, `0` traps), adds `RlRecordFormatter`, `RlStreamDataset` (`hf_rl`, `streaming=True`), and `RlStreamMixer` (strict RLVR vs preference separation), updates `NOTICE.md` (`67` entries), and adds two commercial-clean mixes (`17` RLVR, `14` preference/RM/safety).
45. **[Unified SFT & RL Canonical Structure Contract and 32-Dataset Tulu 3 Expansion](unified_sft_rl_canonical_structure_and_tulu3.md)**
    Adds `CanonicalSampleValidator` (`@PROCESSORS.register("canonical_sample_validator")`) unifying `ChatMessageFormatter`, `RlRecordFormatter`, and `SftLossMask` byte-for-byte, fixes message-list `chosen`/`rejected` preference extraction, `<tool_response>` wrapping parity, double-`<think>` guards, and `wildjailbreak` column mapping, and registers all 25 new Tulu 3 datasets (`138` SFT + `153` RL = `291` YAMLs) with a verified Helion Solar diagram.
46. **[Online RL Pipelines from Scratch in Pure PyTorch: PPO and GRPO](ppo_and_grpo_from_scratch_pipelines.md)**
    Adds pure-PyTorch `ValueHead`, `RolloutSampler`, `PpoConfig`, `PpoLoss` (GAE + clipped policy/value + entropy + k3 KL), `PpoMetrics`/`GrpoMetrics`, `PpoStep`/`PpoRunner`, `GrpoRunner` (extending `RlvrStep`), `helion-ppo`/`helion-grpo` CLIs, 700M/7B commercial-clean RLVR configs, and a verified Helion Solar PPO vs GRPO diagram.
47. **[Stratified SFT Domain Balancing (40 / 15 / 45) & Unified Prompt Templates](stratified_sft_and_prompt_templates.md)**
    Adds `StratifiedDomainMixer` (`LOADERS["stratified_domain_mixer"]`) enforcing exact deficit-interleaved 40% English / 15% Math / 45% Code balance over 21 commercial-clean SFT datasets (`sft_stratified_commercial_clean.yaml`), plus shared `PromptTemplateRegistry` (`configs/data/prompt_templates.yaml`) wired opt-in into `ChatMessageFormatter` and `RlRecordFormatter` with native-system-turn preservation and a verified Helion Solar diagram.
48. **[How Many Tokens Has Helion Actually Been Pretrained On? A Hugging Face & TensorBoard Audit](hf_pretraining_token_and_tensorboard_analysis.md)**
    Audits every TensorBoard event file, `resolved_config.yaml`, and `dataloader_state.json` on `basaanithanaveenkumar/helion`: exact actual tokens trained (**`250.7M`** on the Stage 2 lineage, **`296.6M`** across all 7B TB steps, **`410.4M`** total incl. 700M ELR), exposes the Stage 1 `37.71B` producer-lookahead vs `196.6M` consumed discrepancy, plots ELR `k=1..8`, MTP `+2..+5`, and MoE balance (`entropy_norm = 0.9998`, `0` dead experts), and gives an honest Chinchilla/compute projection.
