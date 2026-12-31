# CISPO in Helion: Keeping Rare Exploration Gradients Alive with Detached Weights and an FP32 LM Head

![CISPO vs PPO/GRPO architecture diagram contrasting min clipping with detached importance weights and the FP32 LM-head precision fix](assets/rl_cispo_diagram.jpg)
*Figure 1: Side-by-side comparison of PPO/GRPO `min` clipping (left, gradient drops to `0` past `r = 1.28`) versus MiniMax-M1 CISPO detached clamping (right, gradient stays strictly positive past `r = 1.28`), plus the FP32 LM-head projection strip at the bottom.*

## Why

In **Reinforcement Learning with Verifiable Rewards (RLVR)**, a **Language Model (LM)** generates a group of candidate answers for the same prompt and receives a scalar score for each one (for example, `1.0` for a correct math solution and `0.0` for an incorrect one). Methods like **Proximal Policy Optimization (PPO)** and **Group Relative Policy Optimization (GRPO)** prevent unstable updates by clipping the probability ratio between the current policy and the rollout policy.

That `min(...)` clip has a subtle flaw: when the model discovers a rare, surprising reasoning token (like `"Wait"` or `"Actually"`) inside a winning trajectory, its probability ratio quickly jumps past the upper bound (`r > 1.28`). Because the clipped branch of `min(...)` is a constant with respect to the model parameters, the gradient **drops to exactly `0.0`** — cutting off learning on the exact exploration tokens that matter most.

On top of that, running rollouts and updates in **Brain Floating Point 16 (BF16)** or **8-bit Floating Point (FP8)** introduces rounding drift inside the final LM-head projection (`hidden -> logits -> log_softmax`), causing tiny mismatches between rollout and learner log-probabilities before an update even begins.

## What

Helion now implements **Clipped Importance Sampling Policy Optimization (CISPO)** from **MiniMax-M1** (`MiniMax-AI/MiniMax-M1`, 2025) along with its **32-bit Floating Point (FP32)** LM-head precision wrapper:

- `CispoConfig` (`src/helion/rl/config/cispo_config.py`): strict Pydantic configuration with `clip_eps_low=1.0` (disabling lower-bound clipping), `clip_eps_high=0.28`, optional **Kullback-Leibler (KL)** divergence weight `kl_coeff=0.0`, `fp32_lm_head=True`, and bool-rejecting numeric validators.
- `CispoLoss` (`src/helion/rl/algorithms/cispo_loss.py`): detached clamped importance weight so gradients stay alive for every valid token (`exploration_grad_alive_frac = 1.0` when `r > 1.28`, where GRPO drops to `0.0`).
- `Fp32LmHeadWrapper` (`src/helion/rl/policies/fp32_lm_head_wrapper.py`): strict `torch.float32` linear projection and `log_softmax` without mutating BF16/FP8 module weights (`max |err| = 0.000000e+00` vs pure FP32 reference, compared to `2.427578e-02` for a BF16 LM head on our sample batch).
- `CispoStep` (`src/helion/rl/pipelines/cispo_step.py`) and registered `CispoTelemetryMetric` (`@METRICS.register("cispo_telemetry")` in `src/helion/metrics/diagnostics/cispo_telemetry_metric.py`).
- Reference config `configs/training/rl/helion_7b_cispo.yaml` targeting `configs/models/helion_7b/dense_looped_k1_8.yaml`.
- Interactive CPU tutorial notebook: `notebooks/rl/cispo_tutorial.ipynb`.

Headline check from the executed notebook: at importance ratio `r = 1.60` (`> 1.28`) with positive group advantage `A = +0.999998`, **GRPO produces gradient `0.000000`** while **CISPO produces gradient `-0.639999`**, matching the exact analytical expectation `-1.28 * A / 2 = -0.639999`.

![Looping animation showing the importance ratio r sweeping from 0.0 to 2.0: PPO/GRPO gradient drops to zero at 1.28 while CISPO gradient remains flat and alive](assets/rl_cispo_animation.gif)
*Figure 2: Animated sweep of the importance ratio `r = pi / pi_old` from `0.0` to `2.0` for positive advantage `A = +1`. Notice how the dashed red PPO/GRPO curve drops straight to `0.00` at `r = 1.28`, while the solid teal CISPO curve stays alive at `1.28` across the entire exploration zone.*

## Tiny Worked Example (`r = 1.60`)

Suppose we sample a group of `G = 2` single-token rollouts with rewards `[0.0, 1.0]`:

- Mean reward = `0.5`, population std = `0.5`, `adv_eps = 1e-6`.
- Positive rollout advantage: `A = (1.0 - 0.5) / (0.5 + 1e-6) = +0.999998`.
- Old log-probability = `-2.0`. New log-probability = `-2.0 + ln(1.60)`, so `ratio = 1.60 > 1.28`.
- **GRPO (`clip_eps = 0.28`)** computes `-min(1.60 * A, 1.28 * A)`. Since `1.28 * A` is smaller, the constant clipped branch wins and `dL / d(log_prob) = 0.000000`.
- **CISPO (`clip_eps_low = 1.0, clip_eps_high = 0.28`)** computes `-sg[clamp(1.60, 0.0, 1.28)] * A * log_prob = -1.28 * A * log_prob`, where `sg[...]` is stop-gradient (`.detach()`). Averaging over the 2 tokens yields:

```text
dL / d(log_prob) = -(1.28 * 0.999998) / 2 = -0.639999
```

The step size is still bounded at `1.28`, so updates cannot explode, **and** the gradient stays alive so the policy can keep reinforcing rare correct tokens.

## Implementation in Helion

### 1. Core CISPO Loss (`CispoLoss.forward`)

```python
# Step 1: normalize rewards across the rollout group and stop gradient on advantages.
advantages = self.compute_advantages(rewards).detach().unsqueeze(-1)  # (G, 1)
# Step 2: compute clamped importance ratio and detach it as a pure scalar weight.
log_ratio = log_probs - old_log_probs  # (G, T)
ratio = torch.exp(log_ratio.clamp(-10.0, 10.0))  # (G, T)
min_r = max(0.0, 1.0 - self.clip_eps_low)
detached_weight = torch.clamp(ratio, min_r, 1.0 + self.clip_eps_high).detach()  # (G, T)
# Step 3: multiply detached weight by advantage and live log-prob (never kills grad).
pg_loss = -detached_weight * advantages * log_probs  # (G, T)
kl = self._compute_kl(log_probs, ref_log_probs)  # (G, T)
per_token = pg_loss + self.kl_coeff * kl  # (G, T)
# Step 4: mask-average loss and expose CISPO exploration telemetry.
return self._reduce_metrics(per_token, kl, ratio, detached_weight, rewards, token_mask)
```

Notice that `min_r = max(0.0, 1.0 - self.clip_eps_low)`, so setting `clip_eps_low >= 1.0` cleanly disables lower-bound clipping per MiniMax-M1 without ever flipping the sign of the weight.

### 2. Strict FP32 LM Head (`Fp32LmHeadWrapper.forward`)

```python
# Step 1: upcast hidden states to float32 before projection.
hidden_fp32 = hidden_states.float()  # (..., D)
# Step 2: run LM-head linear projection and log_softmax in strict float32.
logits_fp32 = self._project_fp32(hidden_fp32)  # (..., V)
log_probs_fp32 = F.log_softmax(logits_fp32, dim=-1)  # (..., V)
```

For `nn.Linear`, `_project_fp32` calls `F.linear(hidden_fp32, self.lm_head.weight.float(), bias_fp32)` so the wrapped BF16/FP8 weights are never mutated in place while gradients still flow cleanly back to both inputs and weights.

## Measured CPU Sample-Model Results

All numbers below come directly from executing `notebooks/rl/cispo_tutorial.ipynb` on CPU with `TinySampleLM` (`32,960` parameters, `vocab_size=128`, `model_dim=64`, `seed=42`):

| Check | Measured Value |
| --- | --- |
| GRPO gradient at `r = 1.60`, `A = +0.999998` | `0.000000` (killed) |
| CISPO gradient at `r = 1.60`, `A = +0.999998` | `-0.639999` (exact match to `-1.28 * A / 2`) |
| BF16 LM-head token `log_prob` error vs FP32 | `max 2.427578e-02`, `mean 8.399879e-03` |
| `Fp32LmHeadWrapper` token `log_prob` error vs FP32 | `max 0.000000e+00`, `mean 0.000000e+00` |
| 12-step CPU `CispoStep` wall time | `0.012s` |
| Mean `cispo/clipped_token_frac` over 12 steps | `0.444` |
| Mean `cispo/exploration_grad_alive_frac` over 12 steps | `0.917` (`1.000` whenever any token exceeded `1.28`) |

![Three-panel static diagnostic figure showing exact gradient magnitude vs ratio, TinySampleLM 12-step CISPO training curve, and BF16 vs FP32 LM-head token log-prob error histogram](assets/rl_cispo_diagnostics.png)
*Figure 3: Diagnostics produced by `notebooks/rl/cispo_tutorial.ipynb`. Left: exact gradient magnitude with `r = 1.60` highlighted. Center: 12 CPU optimization steps of `TinySampleLM` showing `cispo_loss` and `clipped_frac`. Right: token `log_prob` error histogram showing BF16 drift up to `0.0243` versus zero error with `Fp32LmHeadWrapper`.*

## Honest Limits and Open Work

- **No 7B GPU RLVR run yet:** `configs/training/rl/helion_7b_cispo.yaml` requires a pretrained or supervised fine-tuned checkpoint via `init_from`. The numbers above are strictly from a 32,960-parameter CPU verification model.
- **Unbounded ratio drift without KL:** Because `kl_coeff=0.0` in our toy 12-step run (no reference policy penalty), the mean importance ratio grew to `22.293` by step 12 on fixed toy targets. Real RLVR training should pair CISPO with fresh rollouts, optional `kl_coeff > 0`, or policy synchronization.
- **Try it yourself:** open and run `notebooks/rl/cispo_tutorial.ipynb` — every cell executes on CPU in under a second with zero external data downloads.
