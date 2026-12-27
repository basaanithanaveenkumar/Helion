# Alternating Mixed-Depth Looping (`k = 1..4`) and Faster Convergence in Helion

## Why

A **looped Transformer** runs the same middle stack of layers (`core`) more than once before producing a prediction. That saves parameters — you get extra effective depth without storing extra weights — but it creates two training problems:

1. **Shock at depth changes:** if a model trains only with `k = 1` pass through `core` and suddenly jumps to `k = 4` passes at full learning rate (LR), the hidden states change scale and the gradient norm spikes.
2. **Slow, noisy single-GPU steps:** running `k = 4` passes on every step takes much longer and uses more Video Random Access Memory (VRAM) than `k = 1`, especially on a single 12 GB RTX 3060.

## What

Helion's [`configs/training/pretrain/helion_800m_elr_looped_bf16_muon8bit.yaml`](../../configs/training/pretrain/helion_800m_elr_looped_bf16_muon8bit.yaml) pairs the **`5 + 10 + 4 = 19L` tied-embedding ELR** (Explicit Loop Routing / conditioned recurrent core) model (**`764,484,864`** unique parameters) with an **alternating mixed-depth schedule** implemented in [`StepRunner`](../../src/helion/training/engine/step_runner.py):

- **Alternating 500-step phases** between pure `k = 1` and uniform `k ∈ {1, 2, 3, 4}`.
- **Phase re-warmup** (`0.1× → 1.0×` over 100 steps) at the start of every mixed-depth phase to smooth the transition.
- **Depth-based LR scaling** (`1 / √k`) so deeper loops take smaller, steadier steps.
- **Truncated Backpropagation Through Time (BPTT) = 2** so gradients only flow through the last 2 loop passes when `k = 3` or `k = 4`.

On the RTX 3060 (`12 GiB`, Docker FlashAttention-2, `seq_len = 4096`, `pure_bf16: false`, `muon_8bit`), the `5 + 10 + 4 = 19L` tied model peaks at **`11,167.0 MB`–`11,326.4 MB`** (for `5+9+5` and `4+10+5` respectively in our 2-micro-batch + optimizer-step probe). Note: a full multi-thousand-step convergence run on the `5 + 10 + 4` layout has **not** been measured yet.

---

## A tiny worked example first

Imagine studying a hard textbook chapter (`core`):

- On **easy practice rounds** (Phase 0), you read the chapter **once** (`k = 1`).
- On **deep practice rounds** (Phase 1), for each problem you flip a 4-sided die and read the chapter **1, 2, 3, or 4 times** (`k ∈ {1, 2, 3, 4}`).
- Each time you switch back to deep practice rounds, you **ease in slowly** for the first 100 problems (10% step size ramping up to 100%) instead of sprinting on problem 1.
- Whenever you read the chapter `4` times instead of `1`, you take a **half-size** learning step (`1 / √4 = 0.50×`), because the repeated layer weights accumulate updates from more passes.

That is the entire schedule.

---

## How `k = 1..4` runs across steps in a full run

Settings in [`helion_800m_elr_looped_bf16_muon8bit.yaml`](../../configs/training/pretrain/helion_800m_elr_looped_bf16_muon8bit.yaml#L52-L60) drive [`StepRunner._select_num_loops`](../../src/helion/training/engine/step_runner.py#L48-L63) and [`StepRunner._lr_multiplier`](../../src/helion/training/engine/step_runner.py#L174-L189):

```mermaid
flowchart LR
    P0A["Steps 1–500 (Phase 0)\nAlways k = 1\nGlobal warmup 0 → 1.0×"] --> P1A["Steps 501–1000 (Phase 1)\nUniform k ∈ {1, 2, 3, 4}\nRe-warmup 0.1× → 1.0× (steps 501–600)"]
    P1A --> P0B["Steps 1001–1500 (Phase 0)\nAlways k = 1\nFull base LR (1.0×)"]
    P0B --> P1B["Steps 1501–2000 (Phase 1)\nUniform k ∈ {1, 2, 3, 4}\nRe-warmup 0.1× → 1.0× (steps 1501–1600)"]
    P1B --> R["Repeats until 1 epoch ends\n(max_steps: null)"]
```

### 1. Alternating 500-step phases

Config: `mixed_depth_mode: alternating`, `mixed_depth_phase_steps: 500`, `mixed_depth_k1_prob: null`.

```python
phase = ((step - 1) // 500) % 2
if phase == 0:
    return 1                      # pure k = 1
return rng.randint(1, max_loops)  # uniform {1, 2, 3, 4}
```

- **Phase 0** (steps `1–500`, `1001–1500`, `2001–2500`, …): always **`k = 1`**.
- **Phase 1** (steps `501–1000`, `1501–2000`, `2501–3000`, …): uniform random **`k ∈ {1, 2, 3, 4}`** (`25%` each).
- One value of `k` is picked per **optimizer step** and reused across all `17` micro-batches (`grad_accum_steps: 17`), so gradients are averaged cleanly over identical depth.
- Repeats until the end of the 1-epoch dataset (`max_steps: null`).

### 2. Effective learning-rate multiplier on every step

Three multipliers combine:

1. **Global warmup (`warmup_steps: 500`):** ramps base LR linearly `0 → 1.0×` over steps `1–500`. Because `max_steps: null`, there is no cosine decay schedule — base LR stays at `1.0×` after step `500`.
2. **Phase re-warmup (`phase_rewarmup_steps: 100`, `phase_rewarmup_start_scale: 0.1`):** at the start of every odd phase (`501–600`, `1501–1600`, …), multiplies LR linearly from `0.1× → 1.0×` over 100 steps to smooth the `k = 1 → {1..4}` transition.
3. **Depth LR scaling (`depth_lr_scaling: inv_sqrt_k`):** divides LR by $\sqrt{k}$ whenever `k > 1`:

| Active depth `k` | `inv_sqrt_k` multiplier | Example at step `501` (re-warmup `0.109×`) | Example at step `700` (after re-warmup) |
|---|---|---|---|
| `k = 1` | `1.00×` | `0.109×` | `1.00×` |
| `k = 2` | `0.71×` | `0.077×` | `0.71×` |
| `k = 3` | `0.58×` | `0.063×` | `0.58×` |
| `k = 4` | `0.50×` | `0.055×` | `0.50×` |

### 3. Backpropagation depth (`truncated_bptt_steps: 2`)

During the forward pass, `core` always runs all `k` loop iterations. During the backward pass:

- **`k = 1` or `k = 2`:** gradients flow through **all `k`** loop passes of `core`.
- **`k = 3` or `k = 4`:** gradients only backpropagate through the **last 2** loop passes of `core`. The earlier passes are detached, capping both peak VRAM and exponential gradient amplification through shared weights.

---

## Practical ways to train and converge faster

These are concrete levers ordered from lowest risk to biggest tradeoff:

### Throughput (wall-clock speed)
1. **Verify `DataLoader` / `RollingProducer` keeps GPU utilization near 100%:** because `RollingProducer` runs in a spawned process, check `nvidia-smi` during Phase 0 (`k = 1`), which drains shards fastest.
2. **Use `pure_bf16: true` if you can accept the precision tradeoff:** on the RTX 3060, dropping `fp32` master weights frees ~2–3 GB VRAM and eliminates `fp32 ↔ bf16` casts, allowing a higher micro-batch or full `seq_len = 8192`. (It is intentionally kept `false` in `helion_800m_elr_looped_bf16_muon8bit.yaml` for mixed-precision stability.)
3. **Avoid `torch.compile` on dynamic-loop `GraphModule` without refactoring:** in our RTX 3060 probe, `torch.compile(model)` hit `cache_size_limit = 8` inside `GraphModule._run_node`, gave **0 MB** VRAM savings, and `<1%` speedup.
4. **Right-size `grad_accum_steps`:** larger accumulation reduces how often `Muon8Bit`'s Newton-Schulz orthogonalization runs per token seen. At `seq_len = 4096` and `grad_accum_steps = 17`, one optimizer step processes **`69,632` tokens**.

### Convergence (loss quality per step)
1. **Add a finite `max_steps` (or cooldown) so cosine LR decay actually runs:** with `max_steps: null`, LR stays flat forever after warmup. Even a simple final cooldown (`10–15%` of total steps decaying to `0.1×`) usually drops validation loss significantly.
2. **Shorten or soften the Phase 0 / Phase 1 alternation once stable:** alternating back to pure `k = 1` for 500 steps repeatedly pauses `EntryModulation` training on `k = 2..4`. Once `k = 2..4` is stable, switching to `mixed_depth_mode: warmup_then_sample` (or setting a modest `mixed_depth_k1_prob: 0.4` inside Phase 1) exposes the model to deep loops more continuously.
3. **Tune `phase_rewarmup_steps` only if loss spikes:** `100` steps (`20%` of a 500-step phase) is safe and conservative; if step `501` and `1501` stay smooth with low `grad_norm`, lowering it to `50` steps gives the model more time at full LR in each odd phase.
4. **Enable per-`k` validation on a static `val_cache_dir`:** comparing `val/k1/loss` through `val/k4/loss` (plus `domain_perplexity/*` and `pos_loss/*`) tells you immediately whether extra loops are genuinely helping over `k = 1`.
5. **Keep `z_loss_coeff` at `0.0` only while logits stay bounded:** on 12 GB at `seq_len = 4096, k = 4`, even chunked `ZLoss` OOM'd. On larger GPUs (or shorter `seq_len`), re-enabling `z_loss_coeff: 1e-4` helps prevent late-run logit drift.

---

## Limits and open items

- The `5 + 10 + 4 = 19L` tied config (`764.48M` unique params) has **not** yet completed a full multi-thousand-step convergence run; the convergence recommendations above are engineering guidance based on our earlier divergence diagnosis (`lr = 0.02` flat with `grad_accum_steps = 1`), not measured A/B curves for `5 + 10 + 4`.
- Validation skipping is still active when `use_rolling_cache: true` in `src/helion/cli/train.py`, so per-`k` validation logs require a static `val_cache_dir` or removing that guard.
- `checkpoint_every_n_layers` in `GraphModule` currently only skips checkpointing inside `nn.ModuleList` or plain `loop` nodes, not inside `ElrLoopRunner` — setting it to `2` gave identical VRAM and step time on this model.
