# Bounded Rolling Token Cache & Pi-Co (512M) Token Budget

## Why
Pretraining on multi-billion-token corpora creates a practical storage problem on fixed disks (like a 100 GB Google Colab drive): raw web JSON/Parquet downloads quickly fill the SSD, while streaming and tokenizing live inside the training loop stalls the GPU whenever the network hiccups.

At the same time, ablations (like our 2×2 **Pi-Co 512M** matrix) need exact token math and reproducible shard order so every model variant sees the same data.

## What
We built a **configurable bounded rolling token-shard cache** (`budget_gb`, default `50.0`) split across 3 focused classes — **`RollingManifest`**, **`RollingProducer`**, and **`RollingTokenDataset`** (`@DATASETS.register("rolling_token")`) — and raised all 4 Pi-Co ablation configs from `10,000` to **`20,000` steps** (**`1.31B` tokens** at `65,536 tok/step`).

**Verified result:**
- **18/18** mirrored rolling-cache unit tests passed (`ruff` clean, **813/813** full suite passed).
- Bounded rolling runs match an unbounded run **batch-for-batch** across shard boundaries while enforcing `budget_gb` and evicting shards **only after checkpoints**.

---

## How the Rolling Cache Works
```mermaid
flowchart LR
    S["HF Source Callbacks\n(download -> yield docs -> delete tmp)"] --> P["RollingProducer (CPU)\nencode -> uint16 shard_NNNNNN.bin"]
    P -->|"write .tmp -> os.replace\nappend SHA-256"| M[("manifest.jsonl\n<= budget_gb")]
    M -->|"pause when full"| P
    M -->|"memmap read\n(never evicts on read)"| D["RollingTokenDataset\nbatch(step) -> GPU"]
    D -->|"only AFTER checkpoint saved:\non_checkpoint(next_step)"| E["mark_evicted -> unlink .bin"]
    E -->|"frees space"| P
```

### Step by Step
1. **Producer (`RollingProducer`) — downloads & packs ahead on CPU**
   - Calls each source callback with `cache_dir / "_tmp"`. The callback downloads one file, yields document strings, and deletes its temp file.
   - Encodes text into `uint16` (or `int32`) token IDs with explicit bounds checking so IDs never silently wrap.
   - Writes each shard atomically (`shard_NNNNNN.bin.tmp` → `os.replace`), validates `shard_tokens * bytes_per_token <= budget_bytes` to prevent deadlock, and removes any stale `producer.done` on resume.
   - **Budget backpressure:** Before writing a shard, checks `manifest.total_ready_bytes() + shard_bytes <= budget_gb`. If full, it sleeps `poll_seconds` until the trainer evicts old shards.
   - Appends shard metadata + **SHA-256** + `[first_token, last_token)` range to `manifest.jsonl`, then writes `producer.done` when all sources finish.
2. **Manifest (`RollingManifest`) — crash-safe ledger**
   - Append-only `manifest.jsonl` guarded by `fcntl.flock` + `fsync` so the producer and trainer can safely read and write concurrently.
   - Enforces required keys on `"ready"` entries and raises line-numbered `ValueError` on corrupt JSONL lines.
3. **Reader (`RollingTokenDataset`) — feeds the GPU**
   - `batch(step)` returns a `(batch_size, seq_len)` `int64` tensor (`inputs = x[:, :-1]`, `targets = x[:, 1:]`), reading seamlessly across shard boundaries via cached `np.memmap`.
   - Waits if the next shard isn't ready yet and accumulates `ds.stall_s` so you can spot producer lag immediately.
   - Raises `RuntimeError` if a requested token falls inside an already-evicted shard, and `EOFError` if `producer.done` exists with insufficient tokens remaining.
   - **Never evicts on read.**
   - `on_checkpoint(next_step)` runs **only after** a checkpoint is saved: marks shards with `last_token <= next_step * batch_size * seq_len` as `"evicted"` in `manifest.jsonl` **first**, then deletes the `.bin` file (eliminating the TOCTOU race and freeing budget for the producer).

### Minimal Example
```python
from helion.data.datasets.rolling_token_dataset import RollingTokenDataset
from helion.data.packing.rolling_producer import RollingProducer

# Optional deadlock guard: budget must fit 1 checkpoint interval + lookahead shards
RollingTokenDataset.validate_budget_for_checkpoint(
    budget_bytes=50 * 1024**3,
    tokens_per_checkpoint=10_000 * 65_536,
    shard_bytes=200 * 1024**2,
    min_lookahead_shards=2,
)

# Process 1 (CPU producer)
producer = RollingProducer("data/cache/rolling", budget_gb=50.0, shard_tokens=100_000_000)
producer.produce(sources, encode_fn=tokenizer.encode, eos_id=65280)

# Process 2 (GPU trainer)
ds = RollingTokenDataset("data/cache/rolling", seq_len=8192, batch_size=2)
x = ds.batch(step)           # (2, 8192) int64
ds.on_checkpoint(step + 1)   # call ONLY after saving checkpoint
```

*(Source files: [`rolling_manifest.py`](../../src/helion/data/packing/rolling_manifest.py), [`rolling_producer.py`](../../src/helion/data/packing/rolling_producer.py), [`rolling_token_dataset.py`](../../src/helion/data/datasets/rolling_token_dataset.py).)*

---

## Pi-Co (512M) Token Budget (`max_steps: 20000`)

All four matched Pi-Co ablation configs (`pi_co.yaml`, `pi_co_moe.yaml`, `pi_co_looped.yaml`, `pi_co_moe_looped.yaml`) share the exact same token schedule:

| Setting | Value |
| :--- | ---: |
| `batch_size` | `2` |
| `grad_accum_steps` | `4` |
| `seq_len` | `8,192` |
| **Tokens per step** (`2 × 4 × 8,192`) | **`65,536` tokens/step** |
| `max_steps` | **`20,000`** |
| **Total tokens consumed** (`20,000 × 65,536`) | **`1,310,720,000` (~1.31B tokens)** |

- **Previous budget (`10,000` steps):** `655,360,000` (~655M tokens).
- **Chinchilla reference (`helion_512m` / `510.74M` params):** **`~10.2B` unique tokens** (`~155,640` steps at `65,536` tok/step).

## Honest Limits & Open Work
- **Current static cache is still small:** `data/cache/tokens/pretrain_train/manifest.json` currently holds only **`4,396,538` unique tokens (`~4.40M`)**. Running `20,000` steps against that static cache repeats the same data **~298 times** — pack a larger cache or wire the rolling cache to live streaming sources before running full ablations.
- **Not yet wired into `Trainer`:** `RollingTokenDataset` is unit-tested standalone (with background producer threads), not yet connected as the default loader inside `Trainer`.
- **When rolling pays off:** With `329 GB` free locally, static caches up to `25B` tokens (`50 GB` in `uint16`) already fit without eviction. Rolling shines on **100 GB Colab disks** and **>25B-token runs**.
