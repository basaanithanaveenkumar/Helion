# DAPO in Helion: Decoupled Clip and Dynamic Sampling Policy Optimization

![DAPO: 4 Fixes Over Vanilla GRPO](assets/rl_dapo_diagram.jpg)
*Figure 1. Overview of the four targeted fixes DAPO applies on top of vanilla Group Relative Policy Optimization (GRPO): Soft Overlong Shaping (Eq. 13), Dynamic Sampling, Clip-Higher, and Token-Level Loss (Eq. 8).*

## Why

Training a large language model (LLM) to solve verifiable reasoning tasks—such as math proofs or unit-tested code—often uses **Reinforcement Learning with Verifiable Rewards (RLVR)** via **Group Relative Policy Optimization (GRPO)**. Unlike standard cross-entropy pretraining, where every next token has a ground-truth label, GRPO samples a group of `G` candidate answers (**rollouts**) per prompt, scores each answer with a verifier (**reward**), and nudges the model (**policy**) toward answers that beat the group average.

In practice, vanilla GRPO hits four failure modes:

1. **Entropy collapse.** Symmetric probability-ratio clipping `[0.80, 1.20]` caps upside moves on rare, high-value reasoning tokens just as tightly as downside moves, causing the policy to stop exploring too early.
2. **Dead batches.** When every rollout in a prompt group fails (`[0, 0, 0, 0]`) or passes (`[1, 1, 1, 1]`), reward variance is zero, advantages collapse to `0`, and the optimizer step wastes compute.
3. **Length bias.** Averaging loss *per sequence* gives short wrong answers a larger per-token gradient than long multi-step reasoning chains.
4. **Truncation cliffs.** Assigning a sharp cliff penalty at `max_len` punishes near-complete reasoning chains that barely exceeded the token budget.

## What

Helion now implements **DAPO (Decoupled Clip and Dynamic Sampling Policy Optimization, Yu et al., 2025, `arXiv:2503.14476`)** as a modular, tested post-training package under `src/helion/rl/` with:

- `DapoConfig` (`StrictModel` with boolean rejection and cross-field validation),
- `OverlongRewardShaper` (DAPO Eq. 13 smooth linear buffer penalty),
- `DapoDynamicSampler` (drops zero-variance prompt groups and reports `zero_var_frac`),
- `DapoLoss` (decoupled Clip-Higher `[1 - clip_eps_low, 1 + clip_eps_high]`, token-level Eq. 8 averaging, optional sequence-level ablation, and optional unbiased Schulman k3 Kullback–Leibler (KL) divergence penalty),
- `DapoStep` (orchestrates shaping, filtering, safe zero-group step skipping, clipping, and optimizer step),
- `DapoTelemetryMetric` (registered as `dapo_telemetry` in `METRICS`, emitting `dapo/*` keys only when active),
- `configs/training/rl/helion_7b_dapo.yaml` (referencing `configs/models/helion_7b/dense_looped_k1_8.yaml`), and
- an interactive beginner-friendly notebook with a live CPU sample model, diagram, and looping animation.

**Headline CPU sample-model result:** On a tiny `19,980`-parameter GRU policy solving verifiable modulo-10 addition (`a + b mod 10`), 30 live `DapoStep` updates finished in **`0.08 s`** on CPU and lifted mean exact-match reward from **`0.042` (step 1) → `0.667` (step 30)** with `0` errors across 58 unit tests.

![Helion DAPO Looping Animation](assets/rl_dapo_animation.gif)
*Figure 2. Looping animation showing how (1) Clip-Higher expands the upper ratio bound from `1.20` to `1.28`, (2) Dynamic Sampling drops zero-variance `0/G` and `G/G` prompt groups while keeping mixed groups, and (3) Soft Overlong Shaping ramps smoothly from `0` to `-penalty` across `(L_max - L_cache, L_max]`.*

## Worked Example From Scratch

Suppose we sample `G = 4` rollouts for `N = 3` prompts with `L_max = 16`, `L_cache = 4`, and `penalty_factor = 1.0` (so the buffer starts at `16 - 4 = 12`):

- **Prompt 0** has rewards `[0, 0, 0, 0]` and lengths `[8, 10, 9, 11]` → zero variance → **dropped (`dropped_all_fail = 1`)**.
- **Prompt 1** has rewards `[1, 1, 1, 1]` and lengths `[7, 8, 6, 9]` → zero variance → **dropped (`dropped_all_pass = 1`)**.
- **Prompt 2** has rewards `[1, 0, 1, 0]` and lengths `[8, 10, 14, 18]`:
  - `len = 8 <= 12`: penalty `0.0` (shaped reward `1.0`).
  - `len = 10 <= 12`: penalty `0.0` (shaped reward `0.0`).
  - `len = 14` (midpoint of `(12, 16]`): penalty `-(14 - 12) / 4 = -0.5` (shaped reward `0.5`).
  - `len = 18 > 16` (truncated): capped penalty `-1.0` (shaped reward `-1.0`).
  - Mixed rewards → **kept (`kept_indices = [2]`, `zero_var_frac = 0.667`)**.

On that kept group with unequal rollout lengths `[4, 2, 5, 6]` and a good token ratio pushed to `1.25`:

| Loss Variant | Clip Bounds | Reduction | Measured Loss |
| --- | --- | --- | --- |
| `GrpoLoss` (vanilla) | `[0.80, 1.20]` | Token-level | `+0.07358` |
| `DapoLoss` (ablation) | `[0.80, 1.28]` | Sequence-level | `-0.07395` |
| `DapoLoss` (default) | `[0.80, 1.28]` | Token-level (Eq. 8) | `+0.05966` |

Because `1.25` stays below `1.28` without clipping, `DapoLoss` yields a lower (better) objective than vanilla `GrpoLoss` (`+0.05966` vs `+0.07358`) while preserving equal gradient weight per valid token.

## Core Implementation

### Decoupled Clip-Higher & Token-Level Loss (`DapoLoss`)

```python
# Step 1: compute detached group-relative advantages.
advantages = self.compute_advantages(rewards).detach().unsqueeze(-1)  # (..., 1)
# Step 2: compute decoupled Clip-Higher policy ratio surrogate.
log_ratio = log_probs - old_log_probs  # (..., T)
ratio = torch.exp(log_ratio.clamp(-10.0, 10.0))  # (..., T)
low_bound = 1.0 - self.clip_eps_low
high_bound = 1.0 + self.clip_eps_high
clipped = ratio.clamp(low_bound, high_bound)  # (..., T)
pg_loss = -torch.minimum(ratio * advantages, clipped * advantages)  # (..., T)
```

### Smooth Overlong Penalty (`OverlongRewardShaper`)

```python
buffer_start = float(self.max_len - self.buffer_len)
excess = lengths_f - buffer_start  # (...)
ramp = -(excess / float(self.buffer_len)) * self.penalty_factor  # (...)
# Clamp penalty into [-penalty_factor, 0]: 0 below buffer, linear inside, capped beyond max_len.
penalties = ramp.clamp(min=-self.penalty_factor, max=0.0)  # (...)
shaped_rewards = rewards + penalties  # (...)
```

## Live CPU Sample-Model Run

![Helion DAPO Tiny Arithmetic LM Summary](assets/rl_dapo_summary.png)
*Figure 3. Thirty live `DapoStep` updates on a `19,980`-parameter GRU policy trained on CPU (`0.08 s` total). Exact-match reward climbs from `0.042` to `0.667` while Dynamic Sampling automatically drops occasional zero-variance groups (`dapo/zero_var_frac = 0.0167`).*

| Metric (`DapoTelemetryMetric`) | Mean Over 30 Steps |
| --- | --- |
| `dapo/mean_reward` (shaped) | `0.3719` |
| `dapo/zero_var_frac` | `0.0167` |
| `dapo/overlong_penalty_mean` | `-0.1288` |
| `dapo/kept_groups` | `5.90` / `6` |
| `dapo/skipped_step` | `0.0` |

## Interactive Tutorial Notebook

Run the full walkthrough step by step (including the plain-English RL primer, side-by-side GRPO vs DAPO comparison, live tiny-LM training loop, and animation generator):

- [`notebooks/rl/dapo_tutorial.ipynb`](../../notebooks/rl/dapo_tutorial.ipynb)

## Honest Limits & What Is Still Open

- **No 7B GPU benchmark yet.** The measured numbers above are from a CPU-only `19,980`-parameter toy arithmetic policy verifying algorithmic correctness and telemetry wiring.
- **On-policy `old_log_probs == log_probs` in the toy loop.** Because the notebook performs one optimizer step per sampled batch, the probability ratio starts at `1.0` (`clip_high_frac = 0.0`); multi-epoch mini-batch PPO updates will exercise clipping actively.
- **Checkpoint requirement for 7B runs.** `configs/training/rl/helion_7b_dapo.yaml` intentionally sets `init_from: null` so real RL runs fail loudly unless pointed at a pretrained/midtrained checkpoint.
- **DAPO uses `kl_coeff = 0.0` by default.** Enabling a reference KL penalty requires passing `ref_log_probs` explicitly from a frozen reference model.
