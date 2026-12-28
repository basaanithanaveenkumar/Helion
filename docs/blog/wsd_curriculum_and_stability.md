# WSD Curriculum, `batch=1` Interleaving, Stability Safeguards & ABF vs YaRN

## Why

Classic single-pass cosine pretraining locks you into a fixed token budget before you start. If you want to extend training, swap in a cleaner math dataset, or compare decay curves, you have to re-run from scratch. Worse, streaming datasets sequentially (all English, then all Math, then all Code) means every `batch_size=1` step sees only one domain, causing noisy gradients and forgetting.

## What

Helion now ships a complete **5-phase Warmup-Stable-Decay (WSD) pretraining stack** using strictly commercial-permissive streaming datasets:

1. **`WsdSchedule`** (`@SCHEDULES.register("wsd")`) with pluggable `minus_sqrt`, `linear`, and `cosine` decay curves plus automatic **`pre_decay.pt`** checkpointing before cooldown.
2. **Interleaved, `batch=1`-safe streaming** (`interleave: true` + `max_doc_chars: 6000` in `WeightedDatasetStreamer`) with `wsd_phase1_stable.yaml` (`60%` Prose / `25%` Code / `15%` Math) and `wsd_phase2_cooldown.yaml` (`38%` Prose / `32%` Code / `30%` Math).
3. **Stability safeguards:** OLMo-2-style `RepeatedNgramFilter` (drops documents with `>= 32` repeats of any `1–13`-token span) and `DocumentMask` (intra-document causal masking across `<|eos|>` boundaries).
4. **Micro-anneal auditing config** (`configs/training/pretrain/wsd_micro_anneal.yaml`) to branch from `pre_decay.pt` and compare `minus_sqrt` vs `linear` on continuous `val/bits_per_byte` and per-domain loss before committing the full cooldown budget.
5. **Explicit `RopeScaling`** separating **ABF** (base frequency scaling, `mscale = 1.0`) from **YaRN** (NTK-by-parts frequency blend + `mscale > 1.0`).

---

## How It Works (Step by Step)

### 1. Why `WsdSchedule` Saves a `pre_decay.pt` Checkpoint
With `total_steps: null`, the learning rate warms up once and stays flat on a stable plateau. Right before cooldown begins (`remaining_unconsumed_tokens <= cooldown_steps * tokens_per_opt_step`), `Trainer` atomically writes **`pre_decay.pt`**. You can then branch fast `1B–5B`-token **micro-anneals** from that exact checkpoint to test new datasets or compare `decay_type: minus_sqrt` against `decay_type: linear`.

### 2. Why `interleave: true` Works Even at `batch_size = 1`
Instead of finishing all English documents before starting Math or Code, `WeightedDatasetStreamer._iter_interleaved()` pulls documents in a seeded weighted round-robin from all active Hugging Face streams at once. Because `max_doc_chars: 6000` prevents any single huge file from filling an entire `8K` window, **even a single `batch=1` sequence contains English, Code, and Math in the target proportions**.

### 3. Stability Safeguards
- **`RepeatedNgramFilter`**: catches degenerate HTML tables, logs, or base64 dumps (`>= 32` repeated spans) before tokenization.
- **`DocumentMask`**: assigns incrementing `doc_id`s right after each `<|eos|>` token and restricts causal attention so Document B never attends to Document A.

### 4. Honest Caveats (Not Overclaiming)
- **`minus_sqrt` vs `linear`:** `1 - sqrt` is a solid default, not a guaranteed winner over a well-tuned linear decay at the same horizon. Run a micro-anneal A/B test on `pre_decay.pt` before locking your final cooldown.
- **Epoch counts & ratios:** our `60/25/15` → `38/32/30` splits are **priors to be audited**, not optimal constants. Repeating a narrow, high-diversity math slice 2–3× behaves very differently from repeating a broad synthetic corpus.
- **`fineweb_edu` capacity:** `sample-10BT` caps around ~10B tokens. Switch the subset to `sample-100BT` for `70B+` runs.
- **ABF vs YaRN:** they are **not** interchangeable drop-ins; YaRN modifies both frequency bands and attention temperature (`mscale`), so always validate short-context `val/bits_per_byte` regression when extending to `16K–64K`.
