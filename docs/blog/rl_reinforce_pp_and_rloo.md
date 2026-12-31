# Critic-Free Policy Gradients in Helion: REINFORCE++ & RLOO

## Why

After **SFT** (Supervised Fine-Tuning), **LLMs** (Large Language Models) often improve dramatically on math, code, and verifiable reasoning via **RL** (Reinforcement Learning) post-training. Standard **PPO** (Proximal Policy Optimization) trains a second **critic** (value) network nearly as large as the policy model just to estimate expected reward — doubling optimizer and activation memory.

Simpler **critic-free** methods avoid the critic entirely, but raw **REINFORCE** has a severe flaw: it multiplies the scalar outcome reward `r` straight into every token's log-probability gradient. When rewards are positive or shifted (for example, `r = 5.0` for a weak answer and `r = 7.0` for a great answer), *both* answers get reinforced, causing high gradient variance and slow, noisy learning.

**RLOO** (*REINFORCE Leave-One-Out*, `arXiv:2402.14740`, Ahmadian et al., 2024) and **REINFORCE++** (`arXiv:2501.03262`, Hu et al., 2025) solve this from two complementary angles — both **without a critic network**:
- **RLOO** subtracts an exact, **strictly unbiased** leave-one-out baseline computed from the *other* `G - 1` rollouts in the same prompt group.
- **REINFORCE++** shapes rewards per token with a **KL** (Kullback-Leibler) penalty against the frozen reference policy, accumulates reverse returns, **whitens advantages globally** across all valid tokens in the batch (instead of normalizing inside tiny groups), and applies PPO clipping.

## What

This change adds production-ready **REINFORCE++** and **RLOO** components to `src/helion/rl/`, plus a registered diagnostic metric, a Helion 7B **YAML** (Yet Another Markup Language) config template, a beginner-friendly executed tutorial notebook, a static comparison figure, and a looping animation:

- `ReinforcePpConfig` (`src/helion/rl/config/reinforce_pp_config.py`): strict Pydantic config (`extra="forbid"`, `frozen=True`) supporting `mode: "reinforce_pp" | "rloo"` with bool-rejecting numeric validators.
- `ReinforcePpLoss` (`src/helion/rl/algorithms/reinforce_pp_loss.py`): reward clamping, last-valid-token outcome reward placement, per-token KL reward shaping, reverse cumulative returns `G_t`, global batch advantage whitening, and PPO ratio clipping `[1 - clip_eps, 1 + clip_eps]`.
- `RlooLoss` (`src/helion/rl/algorithms/rloo_loss.py`): exact leave-one-out baseline `b_i = (sum_j r_j - r_i) / (G - 1)` for `(G, T)`, `(B*G, T)`, and `(B, G, T)` inputs, optional length normalization ablation, and optional KL penalty.
- `ReinforcePpStep` (`src/helion/rl/pipelines/reinforce_pp_step.py`): single-step dispatcher running either loss, clipping gradients, stepping the optimizer, and emitting telemetry.
- `ReinforceTelemetryMetric` (`@METRICS.register("reinforce_telemetry")`): accumulates `reinforce/loss`, `reinforce/kl`, `reinforce/mean_reward`, `reinforce/adv_std`, and `reinforce/clip_frac` (returning `{}` when absent).
- Config template: `configs/training/rl/helion_7b_reinforce_pp_rloo.yaml` (pointing at `configs/models/helion_7b/dense_looped_k1_8.yaml`).
- Interactive tutorial notebook: `notebooks/rl/reinforce_pp_rloo_tutorial.ipynb` (5 executed code cells, 0 errors, ~1.3s CPU runtime).

![Critic-Free Policy Gradients: Raw REINFORCE vs RLOO vs REINFORCE++](assets/rl_reinforce_pp_rloo_diagram.jpg)
*Notice the progression across the three rows: Raw REINFORCE feeds raw scalar reward straight into log-probs (high variance); RLOO leaves rollout `i` out to form an unbiased baseline `b_i`; REINFORCE++ adds per-token KL shaping, reverse returns `G_t`, global batch whitening across all valid tokens, and PPO clipping.*

## Worked Examples (From Scratch)

### 1. RLOO Leave-One-Out Baseline (`G = 4`)

Suppose a prompt generates 4 rollouts with scalar rewards `[1.0, 2.0, 3.0, 4.0]`. For each rollout `i`, we average the *other* `3` rewards:

| Rollout `i` | Reward `r_i` | Other 3 Rewards | Baseline `b_i` | Advantage `A_i = r_i - b_i` |
| --- | ---: | --- | ---: | ---: |
| 1 | `1.0` | `[2.0, 3.0, 4.0]` | `3.0000` | **`-2.0000`** |
| 2 | `2.0` | `[1.0, 3.0, 4.0]` | `2.6667` | **`-0.6667`** |
| 3 | `3.0` | `[1.0, 2.0, 4.0]` | `2.3333` | **`+0.6667`** |
| 4 | `4.0` | `[1.0, 2.0, 3.0]` | `2.0000` | **`+2.0000`** |

The mean advantage is **exact `0.000000`** by construction, and `A_i` is detached (`requires_grad=False`) so gradients only flow through the policy log-probabilities.

### 2. REINFORCE++ Reverse Cumulative Returns (`kl_coeff = 0.1`)

Suppose a 2-sequence batch has sequence 0 with valid mask `[1, 1, 1, 0]` (`r = 1.0`, last valid index `2`) and sequence 1 with mask `[1, 1, 1, 1]` (`r = 0.0`, last valid index `3`). Subtracting `-kl_coeff * (log_probs - ref_log_probs)` at every valid token and running a reverse cumulative sum (`gamma = 1.0`) gives:

- Seq 0 returns `G_t`: `[1.0000, 1.0200, 1.0000, 0.0000]`
- Seq 1 returns `G_t`: `[0.0000, 0.0100, 0.0000, 0.0100]`

Whitening globally across all 7 valid tokens gives:

- Seq 0 advantages `A_t`: `[1.1411, 1.1815, 1.1411, -0.0000]`
- Seq 1 advantages `A_t`: `[-0.8760, -0.8558, -0.8760, -0.8558]`
- Global valid mean = `0.000000`, std = `0.999998`.

## Key Verbatim Code Paths

### RLOO Exact Leave-One-Out (`RlooLoss.compute_advantages`)

```python
shaped = rewards.clamp(-self.reward_clip, self.reward_clip) if self.reward_clip > 0.0 else rewards
group_sum = shaped.sum(dim=-1, keepdim=True)  # (..., 1)
baselines = (group_sum - shaped) / float(group_size - 1)  # (..., G)
advantages = (shaped - baselines).detach()  # (..., G)
return advantages, baselines.detach()
```

### REINFORCE++ Global Whitening (`ReinforcePpLoss.normalize_advantages`)

```python
detached = returns.detach()  # (N, T)
if not self.global_adv_norm:
    return detached  # (N, T)
mask = torch.ones_like(detached) if token_mask is None else token_mask.to(detached)  # (N, T)
denom = mask.sum().clamp_min(1.0)  # ()
mean = (detached * mask).sum() / denom  # ()
centered = (detached - mean) * mask  # (N, T)
var = (centered * centered).sum() / denom  # ()
std = torch.sqrt(var.clamp_min(0.0))  # ()
return ((detached - mean) / (std + self.adv_eps)) * mask  # (N, T)
```

## Measured CPU Benchmark (`TinySampleLM`, 21,280 Params)

All measurements below come verbatim from executing `notebooks/rl/reinforce_pp_rloo_tutorial.ipynb` on **CPU** (Central Processing Unit) with `seed=42`.

### Gradient Variance Across 50 Random Trials (`+5.0` Reward Offset)

| Method | Gradient Variance | Mean Grad Norm |
| --- | ---: | ---: |
| Raw REINFORCE (no baseline) | `43.8894` | `1.0339` |
| **RLOO (`G = 4`)** | **`3.1498`** | `0.2495` |
| **REINFORCE++ (global whiten)** | **`0.0298`** | `0.0254` |

### 45-Step Training Run on `TinySampleLM` (Wall Time: `1.31s` Total)

Task: generate length-6 sequences where tokens `{12, 13, 14, 15}` earn `+1.0` each on top of a `+2.0` baseline offset (max reward `8.0`). All three methods clip gradient norms to `<= 1.0` identically.

| Method | Init Reward | Final Reward | Mean Post-Clip Grad Norm |
| --- | ---: | ---: | ---: |
| Raw REINFORCE | `4.213` | `8.000` | `0.485` |
| **RLOO** | `4.500` | **`8.000`** | **`0.244`** |
| **REINFORCE++** | `4.688` | **`8.000`** | **`0.263`** |

![RLOO Baseline Subtraction & Policy Gradient Convergence](assets/rl_reinforce_pp_rloo_animation.gif)
*Looping animation showing RLOO leaving each rollout `i` out to form `b_i` (left) alongside live reward convergence of Raw REINFORCE, RLOO, and REINFORCE++ over 45 CPU steps (right).*

![Helion CPU Benchmark: Mean Reward and Post-Clip Gradient Norm](assets/rl_reinforce_pp_rloo_curves.png)
*Notice the right panel: once all rollouts hit max reward `8.0`, RLOO and REINFORCE++ drop cleanly to `0.0` gradient norm (only firing when a rollout explores a suboptimal token), while Raw REINFORCE keeps pushing large gradients because raw reward is still `+8.0`.*

## Interactive Tutorial

Open and run the executed beginner walkthrough: `notebooks/rl/reinforce_pp_rloo_tutorial.ipynb` (includes ASCII flow diagrams, hand-worked numbers, variance tests, `TinySampleLM` comparison, and inline animation).

## Open Limits & Honest Scope

- These numbers measure a **21,280-parameter CPU toy LM** (`TinySampleLM`) to verify math, variance reduction, and API ergonomics — they are **not** full-scale `helion_7b` **RLHF** (Reinforcement Learning from Human Feedback) benchmarks.
- `configs/training/rl/helion_7b_reinforce_pp_rloo.yaml` is a configuration template requiring a pretrained/SFT checkpoint via `init_from` before launching a real GPU post-training run.
- Online rollout generation, vLLM/KV-cache serving, and reward-model training are intentionally out of scope for this PR.
- **Unbiasedness caveat:** RLOO is strictly unbiased when `normalize_by_len=False` (default); enabling `normalize_by_len=True` is provided purely for length-bias ablations.
