# How Many Tokens Has Helion Actually Been Pretrained On? A Hugging Face & TensorBoard Audit

## Why

Before spending hours of GPU compute on **SFT** (Supervised Fine-Tuning) and **RL** (Reinforcement Learning) post-training, you need to know one basic number with certainty: **how many real tokens has the base model actually learned from?**

That sounds trivial—just read the dataloader counter—until you use a rolling streaming producer. In Helion's Stage 1 run, the Hugging Face `dataloader_state.json` reported **`37.71 billion` tokens emitted** (`emitted_total = 37,708,000,000`), while the TensorBoard event file reported only **`242.5 million` tokens seen** (`242,483,200`)! Without auditing the TensorBoard scalars, the exact optimizer batch math, and the dataloader state side by side, it is dangerously easy to overestimate your pretraining budget by **more than 150×**.

## What

Auditing every metadata file, `resolved_config.yaml`, `dataloader_state.json`, and TensorBoard event stream in [`basaanithanaveenkumar/helion`](https://huggingface.co/basaanithanaveenkumar/helion) (without downloading the 66.1 GiB of `.pt` checkpoints) yields these exact, verified totals:

- **7B Stage 2 lineage (`latest.pt` → TB step `825`):** **`250.68M` tokens (`0.251B`)** (`196.61M` Stage 1 base through step `3,000` + `54.07M` Stage 2 across steps `1 → 825`).
- **All 7B TensorBoard compute logged (`3,700 + 825 = 4,525` steps):** **`296.55M` tokens (`0.297B`)**.
- **All runs on Hugging Face combined (including 700M ELR):** **`410.42M` tokens (`0.410B`)**.
- **Headline convergence:** Stage 1 reached **`train/loss_ce = 3.1036`** (min **`2.8450`** @ step `3,550`, perplexity **`17.25`**) at **`4,089–4,106 tok/s`** with zero loss spikes. Stage 2 warm-started with **MTP** (Multi-Token Prediction) and **MoE** (Mixture of Experts), driving `train/loss_ce` from **`4.3199 → 3.0888`** (min **`2.8098`** @ step `775`), **BPB** (Bits Per Byte) from **`1.4300 → 1.0169`** (min **`0.9379`**), and `mtp/loss_ce` from **`11.3479 → 3.7431`** (`2.63× → 1.21×` vs. next-token loss) with **`0` dead experts** (`entropy_norm = 0.99981`).
- **Chinchilla reality check:** A **6.79B**-parameter model is Chinchilla-optimal at roughly **`135.7B` tokens** (20 tokens per parameter). At `~251M–297M` tokens, the HF checkpoints have seen **`~0.18%–0.22%`** of that budget (`~0.04` tokens/parameter).

![Helion Pretraining Loss and Perplexity vs Actual Tokens Trained](assets/hf_pretrain_loss_and_perplexity.png)
*Notice why the 700M curve (slate) drops faster per million tokens than the 7B curve (amber): at `8,192` tokens/step, 700M took **`12,200` optimizer updates** to reach `100M` tokens, whereas 7B at `65,536` tokens/step took only **`1,526` optimizer updates** to see the same `100M` tokens. Once Stage 2 branches off the Stage 1 step-`3,000` checkpoint (`196.6M` tok), its loss briefly rises to `4.32` because of the newly initialized MTP and MoE weights, then catches right back up to Stage 1's trajectory by `~245M` tokens.*

## Progression on Hugging Face

```mermaid
flowchart LR
  A["700M ELR BF16\n13,900 steps · 113.9M tok\nloss 11.19 → 3.38 (min 3.05)"]
  B["7B Stage 1 Dense NTP (k=1)\n3,700 TB steps · 242.5M tok\nckpt step 3,000 = 196.6M tok\nloss 10.83 → 3.10 (min 2.85)"]
  C["7B Stage 2 MTP + ELR Looped MoE\n825 TB steps · +54.1M tok\nckpt step 501 = 32.8M tok\nloss 4.32 → 3.09 (min 2.81)"]
  B -->|"warm-start\n(196.6M tok)"| C
```

### Complete Per-Run Audit Table

| Run Folder (`basaanithanaveenkumar/helion`) | Steps (TB / Ckpt) | Tokens / Step | Actual Tokens (TB / Ckpt) | Wall Time | `loss_ce` (start → end / min) | Perplexity (end / min) | Throughput |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `helion_700m_elr_looped_gqa_bf16_muon8bit_20261228_222140` | `50 → 13,900` / no `.pt` | `8,192` | **`113.87M`** / — | `38.0 h` | `11.19 → 3.38` (`3.05`) | `29.31` (`21.01`) | `~832 tok/s` |
| `helion_7b_dense_looped_k1_8_fp8_rtx6000` (Stage 1) | `1 → 3,700` / `3,000` (`32.4 GiB`) | `65,536` | **`242.48M`** / **`196.61M`** | `16.5 h` | `10.83 → 3.10` (`2.85`) | `22.33` (`17.25`) | `4,089–4,106 tok/s` |
| `helion_7b_dense_looped_k1_8_fp8_rtx6000_mtp_elr_looped_moe` (Stage 2) | `1 → 825` / `501` (`33.7 GiB`) | `65,536` | **`54.07M`** / **`32.83M`** | `6.2 h` | `4.32 → 3.09` (`2.81`) | `21.95` (`16.61`) | `3,633 tok/s` |

*Exact math check:* In both 7B runs, `resolved_config.yaml` confirms `batch_size: 2`, `grad_accum_steps: 4`, and `seq_len: 8192`, so every optimizer step consumes `2 × 4 × 8,192 = 65,536` tokens. For Stage 1, `3,700 × 65,536 = 242,483,200` matches TensorBoard's `tokens_seen` scalar to the single token.

## What Happened Inside Stage 2 (ELR Depth, MTP & MoE)

If you are new to these metrics:

- **Cross-entropy loss (`loss_ce`):** How surprised the model is by the next token (measured in *nats*; lower is better). Perplexity is `e^{loss_ce}`—roughly how many equally likely choices the model feels it is guessing between.
- **Bits per byte (`bits_per_byte`):** Cross-entropy converted into bits per raw UTF-8 byte so you can compare across tokenizers. Stage 2 dropped from **`1.4300 → 1.0169`** (min **`0.9379`** @ step `775`).
- **ELR (Elastic-Loop Recurrent) depth curves (`loss_ce/k1..k8`):** Helion runs its shared 28-layer core `k` times (`k ∈ {1, 2, 4, 6, 8}`). All five depths converge together tightly from `4.1–4.7` down to **`2.83–3.63`**.
- **MTP (Multi-Token Prediction) offset losses (`+2..+5`):** Extra lightweight heads predict 2 to 5 tokens into the future at the same time. Their losses dropped sharply from **`11.2–11.5 → 3.70–3.78`** (min **`3.43–3.51`** @ step `775`), shrinking the `mtp / ntp` loss ratio from **`2.63×` → `1.21×`**.
- **MoE (Mixture of Experts) load balance:** With 1 shared + 8 routed experts (`top_k=2`), *normalized entropy* of `1.0` means every routed expert receives equal traffic, and *imbalance* of `1.0` means max load equals mean load.

![Stage 2 ELR Depth, MTP Offset Losses, and MoE Router Balance](assets/hf_pretrain_elr_and_mtp_curves.png)
*Notice three things: (1) all five ELR depths (`k=1, 2, 4, 6, 8`) improve in lockstep after warmup, (2) the MTP future-token heads (`+2` through `+5`) track tightly with only a small, expected offset gap from `+2` (3.70) to `+5` (3.78), and (3) after the restart at step `502` (vertical dashed line), MoE normalized entropy locks onto **`0.9995–0.9998`** with imbalance **`1.04`** and **`0` dead experts**.*

## Why `dataloader_state.json` Said `37.71B` Tokens

When we opened `dataloader_state.json` for Stage 1 (saved at `latest_step: 3000`), we found:

- **Actually trained (`3,000 × 65,536`):** **`196,608,000` tokens (`196.6M`)**
- **Producer `emitted_total`:** **`37,708,000,000` tokens (`37.71B`)** — **192× ahead!**

Because Stage 1 used `rolling_budget_gb: 70.0`, the background streaming producer kept tokenizing and overwriting rolling shards far faster than the GPU trainer consumed them—pulling **`29.0 million` documents** across the 8 sources (`fineweb_edu` `22.7%`, `swallow_code_v2` `16.9%`, `ultradata_math` `15.9%`, `ultradata_code_l2_py` `13.9%`, `stackv2_edu_python` `11.9%`, `mixturevitae` `11.4%`, `cosmopedia` `6.9%`, `common_corpus` `0.2%`).

In Stage 2, the repo added `consumer_accurate: true` and capped producer lookahead (`stage_init_loader.py`), bringing `emitted_total` down to **`281.79M` tokens** (`8.6×` ahead of the step-`501` checkpoint's `32.83M` consumed tokens).

![Token Accounting Audit: Consumed vs Emitted Tokens and 8-Source Mix](assets/hf_pretrain_tokens_and_mix.png)
*Notice the logarithmic Y-axis on the left: the amber bar for Stage 1's `emitted_total` (`37.7B`) towers over the actual consumed tokens (`196.6M`) by more than two orders of magnitude. On the right, Stage 2 closely matches Stage 1's realized 8-source mix while bringing `common_corpus` up from `0.2%` to `4.5%`.*

## Honest Assessment & Open Limits

1. **Pretraining token budget is still very small:** At `~251M–297M` tokens (`~0.04` tokens/param), the 7B model is only `~0.18%–0.22%` of the way to Chinchilla-optimal (`~135.7B` tokens). SFT and RL GRPO will successfully test the pipelines and alignment format, but strong downstream reasoning and coding capability will require orders of magnitude more pretraining tokens (`10B–100B+`).
2. **TensorBoard `tokens_seen` reset on resume in Stage 2:** On the restart at step `502`, TensorBoard logged `tokens_seen` starting from `0` again (`6.49M` @ step `600`, `19.60M` @ step `800`). Cumulative totals in this post use `step × 65,536` (`54.07M` through step `825`) rather than the reset scalar.
3. **Single-GPU compute physics:** At `4,090 tok/s` (`~353M tok/day`) on 1× RTX PRO 6000 Blackwell:
   - `1B` tokens takes **`~2.8` GPU-days**
   - `10B` tokens takes **`~28.3` GPU-days** (`~3.5` days on 8 GPUs)
   - `136B` Chinchilla-optimal tokens takes **`~385` GPU-days** (`~48` days on 8 GPUs)
4. **Stage 1 & 2 checkpoints trail the latest TB step:** Stage 1's uploaded `latest_pretrain_NTP_K1.pt` is from step `3,000` (TB went to `3,700`), and Stage 2's uploaded `latest.pt` is from step `501` (TB went to `825`), because the pod stopped before the next `save_every_steps: 1000` push.
5. **Config flag nuance (`use_fp8: false` in `resolved_config.yaml`):** Both 7B runs' `resolved_config.yaml` show `precision: bf16, use_fp8: false` at the Trainer config layer because TorchTitan rowwise FP8 is enabled directly by the launch wrapper script outside the legacy TransformerEngine `use_fp8` field.
6. **Zero-byte TB files on failed restarts:** Stage 2's `tb/` directory contains five empty/short restart files (`0` scalar steps) from launch debugging; only the two populated event streams (`1–500` and `502–825`) contribute metrics here.
