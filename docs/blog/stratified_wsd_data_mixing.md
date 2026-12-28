# Stratified WSD Data Mixing in Helion: Pure Sequences, Token-Deficit Scheduling & Zero-Overlap Annealing

## Why

Training a language model on a mix of English prose, code, and math fails silently in four common ways:

1. **Sequential streaming creates domain drift:** reading 100% of English before starting Math or Code pushes gradients sharply toward one domain at a time, causing forgetting and oscillation.
2. **Mid-sequence document mixing leaks context:** packing unrelated domains end-to-end inside a single `8K` sequence lets a Python file attend to an unrelated web article unless every attention kernel masks across `<|eos|>` and resets position IDs.
3. **Random document round-robin skews token ratios:** picking one *document* per turn weights the mix by document length instead of token count — long code files silently crowd out short math proofs.
4. **Sharing datasets across Stable and Cooldown causes accidental replay:** starting Phase 2 at row `0` of the same Hugging Face stream wastes annealing compute repeating Phase 1's opening documents.

## What

Helion replaces ad-hoc mixing with a **stratified, two-phase Warmup-Stable-Decay (WSD) data pipeline** (`configs/data/mixes/wsd_pretrain.yaml`, default across all pretraining configs):

![Helion Token-Deficit Interleaving & Resume Flow](assets/helion_token_deficit_interleaving_flow.jpg)

- **Phase 1 — Stable Foundation (`45%` English · `40%` Code · `15%` Math, `8` datasets, `100%` consumed):**
  - English (`45%`): `fineweb_edu` (`24.0%`, `odc-by`), `mixturevitae` (`10.5%`, `cc-by-4.0`), `cosmopedia` (`6.0%`, `apache-2.0`), `common_corpus` (`4.5%`, `cc-by-4.0` EN)
  - Math (`15%`): `ultradata_math` (`15.0%`, `apache-2.0`)
  - Code (`40%`): `swallow_code_v2` (`16.0%`, `apache-2.0`), `ultradata_code_l2_py` (`13.0%`, `apache-2.0`), `stackv2_edu_python` (`11.0%`, `apache-2.0`)
- **Phase 2 — High-Purity Cooldown / Annealing (`38%` English · `32%` Code · `30%` Math, `9` DISJOINT datasets, `100%` consumed):**
  - English (`38%`): `finepdfs_edu` (`20.0%`, `odc-by`), `nemotron_specialized_generative` (`10.0%`, `cc-by-4.0`), `nemotron_specialized_fact_seeking` (`8.0%`, `cc-by-4.0`)
  - Math (`30%`): `finemath_4plus` (`14.0%`, `odc-by`), `proof_pile_2_algebraic_stack` (`8.0%`, `apache-2.0`), `numinamath_cot` (`8.0%`, `apache-2.0`)
  - Code (`32%`): `opc_annealing_corpus` (`14.0%`, `apache-2.0`), `nemotron_code_concepts` (`10.0%`, `cc-by-4.0`), `nemotron_unconditional_algo` (`8.0%`, `cc-by-4.0`)
- **Zero overlap:** `Phase 1 ∩ Phase 2 = ∅`.

---

## How (Step by Step)

1. **Pure single-domain `8K` sequences (`interleave_unit_tokens: 8192`):**
   Every sequence packed by `RollingProducer._produce_sequence_interleaved()` comes strictly from **one** dataset. Stratification happens across sequences inside each optimizer step (`grad_accum_steps`), never mid-sequence.
2. **Exact cumulative token-deficit scheduling:**
   Instead of `rng.choices(weights)`, the scheduler always picks the active source furthest behind its target cumulative token share:
   ```python
   idx = max(active, key=lambda i: (emitted * norm_w[i]) - emitted_by_source[names[i]])
   ```
   Realized ratios stay within `±1` sequence (`8K` tokens) of target weights and are logged every **`100M` tokens**.
3. **Zero truncation:**
   Documents are never cut at arbitrary character caps like `6,000` chars; they pack intact at token level up to `8,192` tokens.
4. **Crash-safe exact resume with committed snapshots:**
   Phase 1 persists `interleave_state.json` and Phase 2 persists `interleave_state_cooldown.json` (`emitted_total`, `emitted_by_source`, `repeats_by_source`, `docs_consumed_by_source`). Snapshots commit **only after a shard flush succeeds**, rolling back on `stop_event` so unflushed chunks are never skipped.
5. **Commercial-permissive gating + English filtering + code dedup:**
   Every dataset passes `LicensePolicy` (`odc-by`, `cc-by-4.0`, `apache-2.0`), English sources enforce `EnglishFilter`, and code datasets run O(1) 64-bit `blake2b` exact deduplication.

---

## Design Principles Behind These Decisions

1. **Balance by tokens, not documents:** training loss and FLOPs scale with tokens, so quotas must be measured in tokens using the real `super_bpe_64k` tokenizer.
2. **Keep sequences clean, mix at batch level:** single-domain `8K` sequences protect long-range reasoning without requiring every attention kernel to carry cross-domain masking overhead.
3. **Separate diversity from purity (disjoint phases):** broad Phase 1 teaches syntax, language, and knowledge; disjoint Phase 2 annealing sharpens math, algorithms, and factual density with zero accidental replay.
4. **Fail loudly, never silently:** capped mixes raise `RuntimeError` (`on_exhaust: error`) if a source runs dry early unless `on_exhaust: repeat` + `max_repeats` is explicitly configured; `100%` mixes use `total_tokens: null` + `on_exhaust: finish`.
5. **Commit state only after durability:** resume counters advance strictly after atomic shard writes succeed — never on in-flight buffers.
6. **Decouple full epoch from smoke runs:** defaults use `max_steps: null, num_epochs: 1` for full-dataset runs; smaller runs pass `--max-steps N`.

---

## Honest Limits

- Once a smaller dataset hits EOF under `total_tokens: null, on_exhaust: finish`, it leaves the active pool and the remaining larger datasets finish streaming cleanly — so late tail ratios reflect whichever datasets still have remaining tokens.
- Same-domain documents packed in one `8K` window still benefit from wiring `DocumentMask` + `position_ids_from_eos` directly into FlashAttention/SWA kernels (`cu_seqlens` path).
- Weight splits (`45/40/15` → `38/32/30`) are principled starting priors; validate cooldown mix sensitivity with a `pre_decay.pt` micro-anneal (`wsd_micro_anneal.yaml`).
