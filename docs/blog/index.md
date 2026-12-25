# Helion Engineering Blog

Plain-language posts explaining every major Helion subsystem from scratch, with design justifications, Mermaid diagrams, and real measured numbers.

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
