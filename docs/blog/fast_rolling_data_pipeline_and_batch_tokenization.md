# Keeping the GPU Fed: Parallel Rolling Prefetch, Batch Rust Tokenization & Cached Shards

## Why

During live 7B pretraining on an **NVIDIA RTX PRO 6000 Blackwell**, even when the graphics processing unit (**GPU**) math itself is fast, training slows down whenever the central processing unit (**CPU**) cannot prepare the next batch of tokens in time. That shows up as periodic gaps where GPU utilization drops to 0%.

Our streaming data pipeline had four quiet bottlenecks:

1. **One document at a time:** `HelionTokenizer.encode()` called into the Rust tokenizer library inside a Python loop once per document, acquiring a lock and crossing the Python-to-Rust boundary every single time.
2. **One network stream at a time:** `WeightedDatasetStreamer` waited synchronously for one Hugging Face dataset stream to yield a document before asking the next source.
3. **Repeated manifest reads:** `RollingTokenDataset` re-read the entire JavaScript Object Notation (**JSON**) shard manifest from disk on every sample lookup instead of caching it in memory.
4. **Blocking memory copies & invisible wait time:** Host-to-device (**H2D**) copies from CPU random-access memory (**RAM**) to GPU video random-access memory (**VRAM**) waited synchronously, and our step diagnostics did not print how long the GPU waited for data (`wait=Xs`).

## What

In [PR #124](https://github.com/basaanithanaveenkumar/Helion/pull/124), we sped up every stage of Helion's rolling pretraining data pipeline without changing token IDs, cache paths, or checkpoint manifests:

- **Multi-threaded Rust batch tokenization:** Added `HelionTokenizer.encode_batch()` (`5.50M` vs `1.66M tok/s` = **`3.32×` faster**, bit-exact token IDs on `super_bpe_64k`).
- **Parallel per-source document prefetching:** Added `PrefetchDocQueue` (bounded daemon threads per source with shared-deadline shutdown) and thread-safe deduplication locking in `WeightedDatasetStreamer`.
- **Faster rolling shard production:** Vectorized NumPy bounds checks, in-memory Secure Hash Algorithm 256-bit (**SHA-256**) hashing, and buffer-capped rollback in `RollingProducer` (**`3.76×` faster** across 4 simulated delayed sources).
- **Thread-safe `bisect` manifest cache:** `RollingTokenDataset` keeps sorted ready-shard endpoints in memory (`1` manifest read instead of `10+` repeated disk scans).
- **Async H2D transfers & telemetry:** Switched `StepRunner._micro_step()` to `non_blocking=True` H2D copies, bumped `PretrainLoader` `prefetch_factor=4` and default `rolling_prefetch_batches=32`, and added `wait={wait_s:.2f}s` to `Fp8Diagnostics`.

![Helion Data Pipeline & SuperBPE-64k Impact Showcase](assets/helion_impact_data_tokenizer.mp4)
*Silent 30s showcase (1920×1080 @ 60fps): 2.0s kinetic intro + 26.0s impact (`encode_batch()` `3.32×`, `PrefetchDocQueue` `3.76×`, `SuperBPE-64k` `5.43 B/tok EN`, `wait = 0.00s`, lookahead `192× → 8.6×`).*

![Helion Data Pipeline Bar Comparison](assets/helion_impact_data_tokenizer_bars.gif)
*Looping standalone bar comparison (1280×720 @ 30fps, white-and-crimson editorial standard).*

---

## How the Data Pipeline Flows (Before vs After)

Think of training like a kitchen: the GPU is the chef cooking batches, and the CPU pipeline is the prep team fetching, chopping, and plating ingredients.

```mermaid
flowchart LR
    subgraph Before["Before PR #124 (Sequential Prep)"]
        S1["Stream 1 doc"] --> T1["Python loop: encode(doc)"]
        T1 --> H1["SHA-256 + Python checks"]
        H1 --> M1["Re-read manifest on disk"]
        M1 --> C1["Blocking H2D copy"]
    end
    subgraph After["After PR #124 (Parallel Prep)"]
        S2["PrefetchDocQueue per source"] --> T2["Rust encode_batch(texts)"]
        T2 --> H2["Vectorized NumPy + in-memory SHA-256"]
        H2 --> M2["Locked bisect manifest cache"]
        M2 --> C2["Async non_blocking H2D copy"]
    end
```

*What to notice: Every step now runs in parallel or in vectorized batches, and the `bisect` manifest cache removes repeated disk input/output (**I/O**) from the hot path.*

---

## Three Tiny Worked Examples

### 1. Why `encode_batch()` is `3.32×` faster than calling `encode()` in a loop

Suppose you have 64 short documents to tokenize:

- **Before (`encode` loop):** Python grabs the threading lock, toggles `encode_special_tokens`, calls into Rust for **1** document, releases the lock, and repeats **64 times**. Because of Python's Global Interpreter Lock (**GIL**), Rust only gets to use 1 thread per call.
- **After (`encode_batch`):** Python crosses into Rust **once** with a list of 64 strings. The Rust `tokenizers` crate releases the GIL internally and tokenizes all 64 documents across multiple CPU cores at the same time.

Measured on our frozen `super_bpe_64k` tokenizer:

| Method | Measured Throughput | Output Equivalence |
| --- | --- | --- |
| `HelionTokenizer.encode()` loop | `1.66M tok/s` | Baseline |
| `HelionTokenizer.encode_batch()` | **`5.50M tok/s`** (**`3.32×`**) | Bit-exact token IDs |

### 2. Why parallel source prefetching is `3.76×` faster across 4 delayed sources

Imagine 4 dataset streams (`english`, `code`, `math`, `reasoning`), and each network read takes `10 ms`:

- **Before:** Read source A (`10 ms`) → wait → read source B (`10 ms`) → wait → source C (`10 ms`) → wait → source D (`10 ms`) = **`40 ms`** for 4 documents.
- **After:** Each source has its own bounded `PrefetchDocQueue` daemon thread. All 4 reads overlap in wall-clock time → **`~10 ms`** for 4 documents.

In our benchmark with 4 delayed synthetic sources, `RollingProducer` produced shards **`3.76×` faster**.

### 3. Why `bisect` turns manifest lookups from `O(S)` disk reads into `O(log S)` RAM lookups

Suppose your rolling cache has 20 ready shard files covering token positions `[0..80M]` (`4M` tokens per shard):

- **Before:** Every lookup opened `manifest.jsonl` on disk, parsed JSON lines, and scanned linearly to find which shard holds token `53,200,000`.
- **After:** `RollingTokenDataset` caches the sorted list `_ready_ends = [4M, 8M, ..., 80M]` under a lock. `bisect.bisect_right(_ready_ends, 53_200_000)` jumps straight to index `13` in **~5 comparisons** in RAM — zero disk I/O unless the requested token isn't ready yet.

---

## Verbatim Code Snippets

### Multi-threaded Rust batch tokenization (`src/helion/data/tokenization/helion_tokenizer.py`)

```python
    def encode_batch(self, texts: Sequence[str], allow_special: bool = False) -> list[list[int]]:
        """Batch-encode ``texts`` via the multi-threaded Rust backend."""
        if not texts:
            return []
        with self._lock:
            # In HF tokenizers, encode_special_tokens=True forces special strings through BPE.
            self._backend.encode_special_tokens = not allow_special
            encodings = self._backend.encode_batch(list(texts), add_special_tokens=False)
        return [list(enc.ids) for enc in encodings]
```

*What to notice: It preserves the exact same `allow_special=False` prompt-injection safety guard as `encode()`, while paying the Python-to-Rust boundary and lock cost once per batch.*

### Bounded daemon document prefetching (`src/helion/data/packing/prefetch_doc_queue.py`)

```python
class PrefetchDocQueue:
    """Prefetches string documents from an iterable on a daemon thread in batches."""

    def __init__(
        self,
        docs: Iterable[str],
        buffer_docs: int = 128,
        stop_event: Any | None = None,
    ) -> None:
        """Start a daemon thread pulling from ``docs`` into a bounded queue (single-consumer)."""
        if buffer_docs < 1:
            raise ValueError(f"buffer_docs must be >= 1, got {buffer_docs}.")
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=buffer_docs)
        self._external_stop = stop_event
        self._stop = threading.Event()
        self._eof = False
        self._deferred: Any | None = None
        self._thread = threading.Thread(target=self._run, args=(docs,), daemon=True)
        self._thread.start()
```

*What to notice: `maxsize=buffer_docs` bounds memory usage so a fast stream never eats all host RAM, and `stop_event` lets all source threads shut down cleanly together.*

### Thread-safe `bisect` shard lookup (`src/helion/data/datasets/rolling_token_dataset.py`)

```python
    def _find_covering_shard(self, token_pos: int) -> dict[str, Any]:
        """Find the ready shard containing ``token_pos``, waiting if not yet produced."""
        with self._lock:
            pos = bisect.bisect_right(self._ready_ends, token_pos)
            if pos < len(self._ready_entries):
                cached = self._ready_entries[pos]
                if int(cached["first_token"]) <= token_pos:
                    return cached
        while True:
            with self._lock:
                entries = self._refresh_cache_locked()
            for entry in entries:
```

*What to notice: The lock prevents a race between checkpoint eviction (`on_checkpoint`) and background prefetching (`_prefetch_loop`).*

---

## How to Diagnose Whether Data Loading Is Still Bottlenecking You

Look at the new `wait=` field in the `[FP8 Debug]` log lines:

```text
[FP8 Debug step=12/20] ... tok/s=2972 wait=0.02s vram=57.7/85.9GiB
```

- **`wait < 0.05s`:** Data loading is keeping up — the GPU is compute-bound (optimize kernels/checkpointing next).
- **`wait > 0.50s`:** The GPU is stalling on data — check Hugging Face network bandwidth, CPU core count, or `rolling_budget_gb`.

---

## Verification & Honest Limits

- **Unit & integration tests:** All `1,204` tests passed in PR #124 (including rollback exactness when a shard finishes mid-buffer and thread-safety between checkpoint eviction and prefetch).
- **What this does NOT solve:**
  - If the remote Hugging Face Hub throttles downloads or your pod has slow internet, `PrefetchDocQueue` hides jitter across sources but cannot beat raw link bandwidth.
  - PyArrow JSON schema hiccups on external streaming datasets (such as `swallow_code_v2` falling back to Python `json.loads`) still run slower on that individual source, though other sources now run in parallel instead of waiting behind it.
  - At `7B` dense pretraining on a single RTX PRO 6000, once `wait` is near `0.00s`, throughput is dominated by GPU math, optimizer overhead, and gradient checkpointing — covered in our companion post, **[Pushing 7B FP8 Single-GPU Throughput: Fused Muon8Bit, Single-Level Checkpointing & MXFP8](7b_fp8_single_gpu_throughput_muon8bit_ckpt_mxfp8.md)**.
