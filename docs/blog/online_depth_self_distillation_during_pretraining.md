# Online Depth Self-Distillation During Pretraining: Strict All-`k` CE+PPL Gating

**Why**
In a looped language model like **Helion 7B Elastic Latent Recurrence (ELR)**, the same core block of layers runs anywhere from `k = 1` loop (fast) to `k = 8` loops (deep reasoning). Standard mixed-depth pretraining updates `k = 1` only from hard next-token labels — **Cross-Entropy (CE)** — so `k = 1` never gets to learn the richer token-probability distribution discovered when `k = 8` thinks longer. Waiting until after pretraining to run standalone depth distillation works, but leaves free supervision on the table during pretraining itself. Worse, naively distilling `k = 8 → k = 1` on *every* sample hurts early in training when `k = 8` is noisier than shallower depths, and materializing full `(B, 8192, 65536)` logits for both student and teacher blows past single-GPU Video RAM (VRAM).

**What**
We added opt-in **Online Depth Self-Distillation** (`OnlineDepthDistillConfig`, `OnlineDepthDistiller`, `ChunkedKlDistillLoss`, and `OnlineDepthDistillMetric`) directly inside `StepRunner`. On scheduled steps (`every_step`, `every_n_steps`, or `cooldown_only`), the trainer evaluates all candidate depths (`compare_loops: [1, 2, 4, 6, 8]`) on the `k = 1` microbatch and distills `k = 8 → k = 1` via **Kullback–Leibler (KL)** divergence *only* on individual samples where `k = 8` beats **every other `k`** in both CE loss and **Perplexity (PPL)** by configurable percentage margins. Using chunked `lm_head` projection (`chunk_size: 1024`), fp32 KL matches full-logits `DepthDistillLoss` to **`0.000e+00`** absolute difference while shrinking fp32 logits memory from **`8.00 GiB` (student + teacher) to `0.50 GiB`**.

![Online Depth Self-Distillation architecture diagram showing 4-microbatch optimizer step, strict all-k evaluation, per-sample CE+PPL gate, and chunked lm_head KL cutting logits VRAM from 8.00 GiB to 0.50 GiB](assets/online_depth_self_distillation_diagram.jpg)
*Notice how only **Sample 0** (where `k = 8` beats every other `k` by `+12.0%` CE and `+25.9%` PPL) passes into the chunked `lm_head` KL loss, while Samples 1 and 2 are skipped and the other microbatches (`k ∈ {2, 4, 6, 8}`) continue normal CE pretraining.*

---

## 1. The Idea From Scratch (Tiny Worked Example)

Imagine a batch of **3 sequences** evaluated at every loop depth `k ∈ {1, 2, 4, 6, 8}` with thresholds `min_loss_improvement_pct = 5.0` and `min_ppl_improvement_pct = 15.0`:

| Sample | `k=1` CE | `k=2` CE | `k=4` CE | `k=6` CE | `k=8` CE | Best other `k` CE | `k=8` Loss Gain | `k=8` PPL Gain | Distill `k=8 → k=1`? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **0** | `3.00` | `2.80` | `2.60` | `2.50` | **`2.20`** | `2.50` (`k=6`) | **`+12.00%`** | **`+25.92%`** | **Yes** |
| **1** | `2.50` | `2.40` | `2.30` | `2.20` | `2.15` | `2.20` (`k=6`) | `+2.27%` | `+4.88%` | No (gain too small) |
| **2** | `2.10` | `2.05` | **`1.90`** | `2.00` | `2.02` | `1.90` (`k=4`) | `-6.32%` | `-12.75%` | No (`k=4` beat `k=8`) |

Look at what happens on that single optimizer step:
1. **Sample 0** passes both checks (`12.00% >= 5%` CE gain and `25.92% >= 15%` PPL gain), so `k = 1` receives the soft probability guidance of `k = 8` via KL divergence (plus its normal CE loss when `keep_student_ce: true`).
2. **Sample 1** and **Sample 2** are masked out of the KL term completely — zero noisy gradients from weak teacher improvements.
3. The other microbatches in the same optimizer step (`k ∈ {2, 4, 6, 8}`) continue standard CE pretraining on the same pretraining data, keeping deeper loops anchored.

---

## 2. How It Works Inside `StepRunner`

```text
                    ┌──────────────────────────────────────────┐
                    │   Optimizer Step (grad_accum_steps = 4)  │
                    └────────────────────┬─────────────────────┘
                                         │
          ┌──────────────────────────────┼──────────────────────────────┐
          ▼                              ▼                              ▼
   Microbatch (k = 2)            Microbatch (k = 1)             Microbatches (k = 4, 6, 8)
   Standard CE Pretrain          1. Student k=1 fwd (grad)      Standard CE Pretrain
                                 2. If scheduled: eval k=2,4,6,8
                                    under eval() + torch.no_grad()
                                 3. Per-sample strict all-k gate
                                    (CE gain % AND PPL gain %)
                                 4. Qualifying rows only ->
                                    Chunked lm_head KL (k=8 -> k=1)
                                 5. Total = CE + w * KL (or CE only
                                    on rejected rows if keep_student_ce=false)
```

### Memory Safety: Why Chunked `lm_head` KL Matters on 7B @ 8K
With `batch_size = 2`, `seq_len = 8192`, and `vocab_size = 65536`:
- Materializing full fp32 logits for **both** student and teacher simultaneously takes `2 × (2 × 8192 × 65536 × 4 bytes)` = **`8.00 GiB`**.
- `ChunkedKlDistillLoss` projects hidden states in `chunk_size = 1024`-token slices (`(1024, D) @ (D, 65536)`), cutting peak fp32 logits memory to `2 × (1024 × 65536 × 4 bytes)` = **`0.50 GiB`** (a **`16×` reduction**).
- Teacher projections run under `torch.no_grad()` with `lm_head_weight.detach()` and `teacher_hidden.detach()`, so zero gradients ever flow into the teacher path.

---

## 3. Configuration & Schedule Modes

Everything lives under `training.online_depth_distill` in any pretraining config (default `enabled: false`, so existing runs are unchanged). An opt-in 7B RTX PRO 6000 FP8 config ships at `configs/training/pretrain/helion_7b/dense_looped_k1_8_fp8_rtx6000_self_distill.yaml`:

```yaml
online_depth_distill:
  enabled: true
  schedule_mode: every_n_steps    # every_step | every_n_steps | cooldown_only
  every_n_steps: 20               # run every 20 steps after warmup
  start_step: null                # null => start after mixed_depth_warmup_steps (10,000)
  student_loops: 1
  teacher_loops: 8
  compare_loops: [1, 2, 4, 6, 8]  # strict all-k comparison set
  min_loss_improvement_pct: 5.0
  min_ppl_improvement_pct: 15.0
  kl_mode: forward                # forward | reverse
  temperature: 1.0
  distill_weight: 0.5
  keep_student_ce: true
  chunk_size: 1024
```

Observability is handled by the registered `online_depth_distill` metric in `configs/metrics/pretrain.yaml`, emitting `online_distill/kl_loss`, `online_distill/accept_frac`, `online_distill/loss_improv_pct`, and `online_distill/ppl_improv_pct` only on steps where distillation runs (zero extra device-to-host syncs on ordinary steps).

---

## 4. Measured Parity & Honest Limits

| Check | Measured Value |
| --- | --- |
| Full-logits `DepthDistillLoss` vs `ChunkedKlDistillLoss` (`chunk_size=5`, fp32, `B=2, T=16, D=64, V=512`) | **`21.69433212` vs `21.69433212` (`abs_diff = 0.000e+00`)** |
| Reverse KL (`chunk_size=5`, fp32, same batch) | `22.23121262` |
| Peak fp32 logits VRAM (student + teacher, `B=2, T=8192, V=65536`) | **`8.00 GiB` → `0.50 GiB` (`16×` lower)** |

**Honest limits & open items:**
- **Compute overhead on distillation steps:** Evaluating all extra depths (`k ∈ {2, 4, 6, 8}`) adds `2 + 4 + 6 + 8 = 20` extra core-block forward passes (under `no_grad`, no backward) on the distilled microbatch. That is why `schedule_mode: every_n_steps` (default `every_n_steps: 20`) or `cooldown_only` is recommended for single-GPU 7B training rather than `every_step`.
- **No multi-day 7B loss curve yet:** This PR adds the tested, opt-in mechanism and config; live 7B RTX PRO 6000 accuracy/tok/s impact against the baseline `dense_looped_k1_8_fp8_rtx6000.yaml` run has not been measured yet.
- **No external frozen teacher:** Unlike standalone post-RL Dory 2.0 Depth Distillation (which freezes a separate `k=4` checkpoint), online self-distillation uses the live model's own `k=8` weights under `no_grad()`. The strict all-`k` CE+PPL gate prevents distilling weak or noisy teacher outputs.
