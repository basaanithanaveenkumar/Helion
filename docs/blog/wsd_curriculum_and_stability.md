# WSD Curriculum, Token-Deficit Interleaving, Exact Resume & TorchTitan FP8

## Why

Classic single-pass cosine pretraining locks you into a fixed token budget before you start, and naive data mixing introduces three silent bugs: (1) truncating documents at arbitrary character caps breaks long-range `8K` context, (2) mixing unrelated domains inside a single `8K` sequence distracts attention unless masked and position-reset, and (3) random document round-robin skews token ratios by document length and silently drops exhausted streams.

## What

Helion now ships a complete **Warmup-Stable-Decay (WSD)** pretraining, data-engineering, checkpoint-sync, and opt-in **TorchTitan FP8** stack:

![Helion Token-Deficit Interleaving & Resume Flow](assets/helion_token_deficit_interleaving_flow.jpg)

1. **`WsdSchedule`** (`@SCHEDULES.register("wsd")`) with `minus_sqrt`, `linear`, and `cosine` decay curves plus automatic **`pre_decay.pt`** checkpoint saving right before cooldown.
2. **Token-deficit, sequence-level interleaving** (`WeightedDatasetStreamer` + `RollingProducer._produce_sequence_interleaved`):
   - **Zero truncation** (`max_doc_chars` removed).
   - **Pure single-domain `8K` sequences** (mixing happens strictly at the sequence/batch level across `grad_accum_steps`).
   - **Scheduled by cumulative tokens emitted:** picks `argmax((emitted * weight_i) - emitted_by_source[i])` so realized ratios match targets within ±1 sequence.
   - **Loud exhaustion guard:** raises `RuntimeError` by default on capped mixes if a stream runs out early, unless `on_exhaust: repeat` + `max_repeats` is set. Logs realized ratios every **`100M` tokens**.
3. **Exact stream resume:** `interleave_state.json` atomically persists `emitted_total`, `emitted_by_source`, `repeats_by_source`, and `docs_consumed_by_source`. On restart, `RollingProducer` resumes each stream via `itertools.islice(..., skip_docs, None)`, and `HfTextDataset(skip_rows=...)` also supports direct row-offset skipping.
4. **Intra-document masking & position resets:** `DocumentMask` provides `doc_ids_from_eos`, `position_ids_from_eos` (resets to `0` after every `<|eos|>`), and `build_causal_mask(..., window_size=...)` for both full and sliding-window attention (Zhao et al., ACL 2024).
5. **Rationed 5B WSD split** (plus `100%` uncapped `wsd_phase1_stable.yaml` / `wsd_phase2_cooldown.yaml`):
   | Phase | Tokens | English | Code | Math | Repeats |
   | :--- | ---: | ---: | ---: | ---: | :--- |
   | `wsd_phase1_stable_5b.yaml` | `4B` | `72.5%` | `20%` | `7.5%` (`300M`) | `max_repeats: 2` |
   | `wsd_phase2_cooldown_5b.yaml` | `1B` | `60%` | `25%` | `15%` (`150M`) | `max_repeats: 2` |
   Total math = **`450M` (`1.5` passes on a `300M` supply)**. For `70B`, math scales `14×` (`6.3B` tokens).
6. **Automatic timestamped runs & selective HF sync:**
   - `timestamp_output_dir: true` appends `_YYYYMMDD_HHMMSS` to fresh runs (preserved on resume).
   - `hf_sync` enabled by default to private repo **`basaanithanaveenkumar/helion`**, uploading **only** `latest.pt`, `best_*.pt`, and `tb/**` every `2` hours **and** immediately (non-blocking) whenever a new best checkpoint saves (`push_on_best: true`).
   - `save_every_steps: 8000`, `save_only_best: false`.
7. **Opt-in TorchTitan FP8 (`torch_titan_fp8.enabled: false` by default):**
   - Exact setup order: **1) `torchao` stateless dynamic FP8 (`rowwise` / `mxfp8`) → 2) regional `torch.compile` → 3) `FSDP2` (`core_reshard_after_forward: false`, `pipeline_parallel_degree: 1`)**.
   - Avoids delayed-scaling `amax` contamination across `k=1..4` and avoids `K×` redundant FSDP all-gathers on shared looped core weights.

---

## Honest Limits & Open Decisions

- **`minus_sqrt` vs `linear`:** treat `1 - sqrt` as a solid starting point, not a settled winner — run a micro-anneal A/B test on `pre_decay.pt` with `wsd_micro_anneal.yaml` (`10%` vs `15%` math in cooldown is also worth ablating).
- **Attention kernel wiring:** `DocumentMask.build_causal_mask` and `position_ids_from_eos` are implemented and unit-tested, and ready to be wired directly into custom FlashAttention/SWA kernels (`cu_seqlens` path) in a follow-up step.
- **ABF vs YaRN:** `RopeScaling` keeps `abf` (base frequency only, `mscale=1.0`) strictly separate from `yarn` (NTK-by-parts + `mscale>1.0`); validate short-context `val/bits_per_byte` before scaling to `16K–64K`.
- **Note on diagram:** the second Nano Banana diagram (`DocumentMask` side-by-side) hit a temporary `503 UNAVAILABLE` capacity error on `gemini-nano-banana-3` and was skipped rather than retried.
