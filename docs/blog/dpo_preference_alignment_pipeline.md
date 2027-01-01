# End-to-End DPO Preference Alignment Pipeline in Pure PyTorch

## Why

After Supervised Fine-Tuning (**SFT** — teaching a language model to follow instructions from example conversations), we still want to steer it toward **preferred** answers and away from **rejected** ones (hallucinations, verbose filler, or unsafe replies). Standard **RLHF** (Reinforcement Learning from Human Feedback) requires training a separate Reward Model and running an expensive online **PPO** (Proximal Policy Optimization) loop.

**DPO** (Direct Preference Optimization) skips the separate Reward Model altogether and optimizes the language model directly on `(prompt, chosen, rejected)` pairs using a frozen reference copy of the SFT checkpoint. Helion already shipped **153 RL dataset configs** and **CanonicalSampleValidator**, but lacked a pure-PyTorch DPO training pipeline wired into `RlStreamMixer`, `SftLossMask`, `loguru`, and TensorBoard.

## What

We built an end-to-end, pure-PyTorch **DPO preference alignment pipeline** on branch `feat/rl-dpo-pipeline` (**zero `trl` / `transformers` / `peft` dependencies**) — ready to train Helion dense, **MoE** (Mixture of Experts), and looped **ELR** models natively:

- **7 modular pure-PyTorch files** (`52–149` lines each, 1 class/file, `<= 40` lines/function): `DpoConfig`, `DpoLoss`, `DpoPairCollator`, `DpoMetrics`, `DpoStep`, `DpoRunner`, and `helion-dpo` CLI.
- **3 DPO loss modes + optional SFT NLL anchor:** `sigmoid`, `length_normalized`, `ipo` (Identity Preference Optimization), plus label smoothing and `sft_loss_weight` on chosen responses.
- **3 reference modes:** live frozen `ref_model` (`no_grad`), precomputed `ref_chosen_logps` / `ref_rejected_logps`, or `reference_free=True`.
- **100% `SftLossMask` parity:** prompt turns (`system`, `user`, `tool`), `<|im_start|>assistant\n` header, and right-padding are masked to `-100`.
- **Verified offline:** **`1,927` passing tests** (`ruff` 0 errors, `mypy` 0 errors across all 7 files, Section 11 cold review: **`NO BLOCKERS/MAJORS`**).

![Helion DPO Preference Alignment Pipeline](assets/dpo_preference_alignment_pipeline_diagram.jpg)
*Figure 1 — Helion's 4-stage pure-PyTorch DPO pipeline. Notice how `RlStreamMixer` feeds canonical preference pairs into `DpoPairCollator` (masking prompt and pad tokens with `-100`), both the trainable policy $\pi_\theta$ and frozen reference $\pi_{\text{ref}}$ score response log-probabilities, `DpoLoss` applies sigmoid/length-normalized/IPO + optional SFT anchor, and `DpoRunner` persists `train.log`, TensorBoard metrics, and resumable checkpoints.*

---

## Starting from Scratch: How DPO Works (Worked Example)

Suppose we ask the model a question $x$ and have two answers: a **chosen** (better) reply $y^+$ and a **rejected** (worse) reply $y^-$.

For each reply, we add up (or average, in `length_normalized` mode) the **log-probability** of its tokens under:
- our **trainable policy** model $\pi_\theta$, and
- our **frozen reference** model $\pi_{\text{ref}}$ (usually the SFT checkpoint we started from, kept fixed so the model does not drift wildly).

DPO measures how much **more** the policy favors $y^+$ over $y^-$ compared to the reference:

$$\Delta = (\log \pi_\theta(y^+|x) - \log \pi_\theta(y^-|x)) - (\log \pi_{\text{ref}}(y^+|x) - \log \pi_{\text{ref}}(y^-|x))$$

### Tiny Worked Example ($\beta = 0.1$)

Plug in concrete numbers for one pair:
- Policy log-probs: $\log \pi_\theta(y^+|x) = -1.0$, $\log \pi_\theta(y^-|x) = -2.5$ → $\text{pi\_logratio} = +1.5$
- Reference log-probs: $\log \pi_{\text{ref}}(y^+|x) = -1.2$, $\log \pi_{\text{ref}}(y^-|x) = -2.0$ → $\text{ref\_logratio} = +0.8$
- Relative margin: $\Delta = 1.5 - 0.8 = +0.7$

Now compare Helion's modes:
1. **Sigmoid DPO (`loss_type: sigmoid`):**
   $$\mathcal{L}_{\text{DPO}} = -\log \sigma(\beta \Delta) = -\log \sigma(0.1 \times 0.7) = -\log \sigma(0.07) \approx 0.6587$$
   (If $\Delta$ rises to $+10.0$, $\mathcal{L}_{\text{DPO}} = -\log \sigma(1.0) \approx 0.3133$ — pushing the policy to prefer $y^+$ even more.)
2. **Length-Normalized (`loss_type: length_normalized`):** Uses **mean** log-probability per response token instead of the sum, preventing DPO from biasing toward overly short or long replies.
3. **IPO (`loss_type: ipo`):** Replaces $-\log\sigma$ with a squared target margin to reduce overfitting on noisy labels:
   $$\mathcal{L}_{\text{IPO}} = \left(\Delta - \frac{1}{2\beta}\right)^2 = (0.7 - 5.0)^2 = 18.49$$
4. **Optional SFT NLL Anchor (`sft_loss_weight > 0`):** Adds $\lambda \cdot \text{NLL}(y^+|x)$ on the chosen response (Negative Log-Likelihood — standard next-token cross-entropy) to stop chosen probabilities from collapsing during long DPO runs.
5. **Detached Implicit Rewards:** Logged every step with zero gradient impact:
   - $r^+ = \beta (\log \pi_\theta(y^+) - \log \pi_{\text{ref}}(y^+)) = 0.1 \times (-1.0 - (-1.2)) = +0.02$
   - $r^- = \beta (\log \pi_\theta(y^-) - \log \pi_{\text{ref}}(y^-)) = 0.1 \times (-2.5 - (-2.0)) = -0.05$
   - `reward_margin` $= r^+ - r^- = +0.07$, `reward_accuracy` $= 1.0$ ($r^+ > r^-$).

---

## Architecture & Files Added

| Component | Path | Lines | Role |
| :--- | :--- | ---: | :--- |
| `DpoConfig` | `src/helion/rl/config/dpo_config.py` | 60 | Strict YAML-validated config (`_StrictSafeLoader`) |
| `DpoLoss` | `src/helion/losses/objectives/dpo_loss.py` | 149 | `@LOSSES.register("dpo_loss")`, causal shift + 3 DPO modes + SFT anchor |
| `DpoPairCollator` | `src/helion/data/preprocessing/dpo_pair_collator.py` | 87 | `@PROCESSORS.register("dpo_pair_collator")`, `SftLossMask` parity |
| `DpoMetrics` | `src/helion/metrics/quality/dpo_metrics.py` | 52 | `@METRICS.register("dpo_metrics")`, tracks 7 `dpo/*` scalars |
| `DpoStep` | `src/helion/rl/pipelines/dpo_step.py` | 129 | Gradient accumulation, frozen/cached/ref-free $\pi_{\text{ref}}$ |
| `DpoRunner` | `src/helion/rl/pipelines/dpo_runner.py` | 114 | Training loop, `<ckpt_dir>/train.log`, TensorBoard, save/resume |
| `helion-dpo` CLI | `src/helion/cli/dpo.py` | 105 | Thin entry point wired to `RlStreamMixer` + `ExceptionHandler` |

Configs added (all defaulting to `configs/data/mixes/rl_preference_commercial_clean.yaml` with `allow_teacher_tos: false`):
- `configs/metrics/dpo.yaml`
- `configs/training/dpo/helion_700m_dpo.yaml` (`sigmoid`, `beta: 0.1`, `sft_loss_weight: 0.0`)
- `configs/training/dpo/helion_7b_dpo.yaml` (`length_normalized`, `beta: 0.1`, `sft_loss_weight: 0.05`)

### Why Built from Scratch Instead of `trl`?

Helion's data streaming uses Hugging Face `datasets` (`streaming=True`) and checkpoint syncing uses `huggingface_hub` (`HfApi`), but **all RL math, collators, verifiers, and training loops are pure PyTorch**. This avoids `PreTrainedModel` wrappers and lets DPO plug straight into Helion's looped `k=1..8` ELR / MoE `GraphModule`, `SftLossMask`, and future `Muon8Bit`/FP8 optimizations.

---

## Verification & Honest Limits

- **Static Checks:** `ruff check src tests` (`0` errors) and `mypy --follow-imports=silent` across all 7 source files (`0` errors).
- **Tests:** **`1,927 passed, 18 deselected`** (`test_dpo_loss.py`, `test_dpo_pair_collator.py`, `test_dpo_metrics.py`, `test_dpo_pipeline.py` plus full Helion suite; excludes pre-existing `origin/main` failure in `test_hf_run_syncer.py::test_push_once_spawns_separate_cpu_subprocess`).
- **Section 11 Cold Review:** `NO BLOCKERS/MAJORS`.
- **Honest Limits / Open Minor Notes:**
  1. Verified offline on CPU with deterministic batches and a small causal LM — **no live 7B GPU DPO run yet**.
  2. `DpoRunner` logs using `config.log_every_steps` and instantiates `DpoMetrics()` directly rather than dynamically parsing `config.metrics_config`.
  3. `helion-dpo`'s `_iter_preference_batches` returns a one-shot generator, so a finite preference stream would exhaust rather than cycle (live `RlStreamMixer` runs are infinite/large in practice).
  4. `tests/training/engine/test_hf_run_syncer.py::test_push_once_spawns_separate_cpu_subprocess` fails on `origin/main` (`5d19f21`) and was left untouched outside scope.
