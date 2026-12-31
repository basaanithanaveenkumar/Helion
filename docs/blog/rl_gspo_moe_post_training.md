# Group Sequence Policy Optimization (GSPO) for Sparse MoE Post-Training

## Why

When post-training a **Mixture-of-Experts (MoE)** Large Language Model (**LLM**) with **Reinforcement Learning with Verifiable Rewards (RLVR)**, a verifier scores each **whole answer** (sequence) with a single reward (for example, `1.0` for a correct math solution and `0.0` otherwise). Standard **Group Relative Policy Optimization (GRPO)** computes its importance-sampling ratio **per token** rather than per sequence. On sparse MoE models, tiny numerical differences between rollout inference and gradient training flip tokens from one active expert to another. Those flips create wild per-token ratio spikes (`0.34`, `1.85`, `2.10`) that inject high variance into updates and destabilize training.

## What

We added **Group Sequence Policy Optimization (GSPO)** (Zheng et al., 2025, `arXiv:2507.18071`) to Helion's `src/helion/rl/` package, registered its `gspo_telemetry` diagnostic metric, added a ready-to-launch config template for `helion_7b_moe_e17_looped_k1_8`, and published a beginner-friendly interactive notebook with a 4-expert top-2 sparse MoE CPU demo and Helion Solar animation.

On a **controlled cancelling-jitter benchmark** (`G=8`, `T=16`), GSPO reduced importance-ratio standard deviation by **7.5×** (`0.2799 → 0.037475`). On a **tiny 4-expert top-2 sparse MoE language model** (`41,344` params, `36.0%` mean expert flip rate across `20` CPU optimization steps in `0.07s`), GSPO reduced mean importance-ratio standard deviation by **2.94×** (`0.0622 → 0.0211`).

![Token-Level GRPO vs Sequence-Level GSPO Architecture Diagram](assets/rl_gspo_diagram.jpg)
*Figure 1: Side-by-side comparison of token-level GRPO (high-variance spikes from sparse MoE expert flips inside a wide `[0.80, 1.20]` clip band) and sequence-level GSPO (length-normalized geometric mean ratio Eq. 7 inside a tight `[1 - 3e-4, 1 + 4e-4]` clip band).*

---

## Intuition from Scratch (and a Tiny Worked Example)

In RLVR, we prompt the model and sample a group of `G` candidate answers (rollouts) from the old policy `pi_old`. After a verifier assigns a scalar reward `r_i` to each rollout `i`, we compute its **group-relative advantage**:

```text
A_i = (r_i - mean(r)) / (std(r) + adv_eps)
```

Suppose a single 4-token answer has the following per-token log-probability changes (`log pi(t) - log pi_old(t)`) caused by sparse MoE routing jitter:

| Token | `log(pi / pi_old)` | Token ratio `exp(d)` (GRPO) |
| --- | ---: | ---: |
| `t1` | `+0.40` | `1.4918` (clipped!) |
| `t2` | `-0.40` | `0.6703` (clipped!) |
| `t3` | `+0.30` | `1.3499` (clipped!) |
| `t4` | `-0.299` | `0.7416` (clipped!) |

- **GRPO** clips all four tokens aggressively because individual expert flips moved each token far from `1.0`.
- **GSPO (Eq. 7)** takes the **mean of the log-ratios first**, then exponentiates (a geometric mean):

```text
log s_i = (+0.40 - 0.40 + 0.30 - 0.299) / 4 = +0.00025
s_i     = exp(+0.00025)                     = 1.00025
```

Because upward and downward routing flips cancel across the sequence, `s_i` stays near `1.0` with much lower variance. That is why GSPO uses a **much tighter clipping band**: `[1 - 3e-4, 1 + 4e-4]` instead of GRPO's `[0.80, 1.20]`.

![Looping Animation of Token Ratios Collapsing into Sequence Ratio](assets/rl_gspo_animation.gif)
*Figure 2: Looping Helion Solar animation showing 16 noisy per-token ratios from rollout 0 of `TinySparseMoELM` collapsing smoothly into the single geometric-mean GSPO sequence ratio `s_0 = 1.0032`.*

---

## Helion Implementation

Helion adds four focused, single-class modules with mirrored unit tests:

| Component | Module | Responsibility |
| --- | --- | --- |
| `GspoConfig` | `src/helion/rl/config/gspo_config.py` | Frozen `StrictModel` with bool-rejecting numeric validators and GSPO defaults (`clip_eps_low=3e-4`, `clip_eps_high=4e-4`, `variant="sequence"`). |
| `GspoLoss` | `src/helion/rl/algorithms/gspo_loss.py` | Eq. 7 length-normalized sequence ratio, `sequence` and `token_sg` clipped surrogates, detached advantages, and optional Schulman k3 **Kullback–Leibler (KL)** penalty. |
| `GspoStep` | `src/helion/rl/pipelines/gspo_step.py` | Runs backward, gradient clipping, and optimizer step, returning `gspo_*` scalar telemetry. |
| `GspoTelemetryMetric` | `src/helion/metrics/diagnostics/gspo_telemetry_metric.py` | Registered as `@METRICS.register("gspo_telemetry")`; returns `{}` when GSPO keys are absent. |

### Core Eq. 7 Ratio Calculation (`GspoLoss._compute_ratios`)

```python
        token_log_ratio = log_probs - old_log_probs  # (G, T)
        clamped_tok = token_log_ratio.clamp(-_LOG_RATIO_CLAMP, _LOG_RATIO_CLAMP)  # (G, T)
        token_ratio = torch.exp(clamped_tok)  # (G, T)
        log_seq_ratio = (token_log_ratio * mask).sum(dim=-1) / safe_seq_lens  # (G,)
        seq_ratio = torch.exp(log_seq_ratio.clamp(-_LOG_RATIO_CLAMP, _LOG_RATIO_CLAMP))  # (G,)
```

### Stop-Gradient Variant (`variant="token_sg"`)

When per-token gradient weighting is desired without re-introducing token-level ratio variance, GSPO-token attaches the gradient strictly to `log_probs - log_probs.detach()`:

```python
        sg_raw = log_probs - log_probs.detach()  # (G, T)
        sg_delta = sg_raw.clamp(-_LOG_RATIO_CLAMP, _LOG_RATIO_CLAMP)  # (G, T)
        tok_ratio = seq_ratio.detach().unsqueeze(-1) * torch.exp(sg_delta)  # (G, T)
```

Notice that on sequences of equal valid length, `token_sg` and `sequence` produce the exact same forward loss; on sequences of unequal valid length, `token_sg` weights each valid token equally while `sequence` weights each sequence equally.

### 7B MoE Config Template

`configs/training/rl/helion_7b_gspo_moe.yaml` targets `configs/models/helion_7b/moe_e17_looped_k1_8.yaml` with `gspo_telemetry` enabled for both console and TensorBoard logging. It leaves `init_from: null` intentionally to document that RL post-training must start from a pretrained or **Supervised Fine-Tuning (SFT)** checkpoint — never random weights.

---

## Measured CPU Results (Tiny Sparse MoE & Controlled Jitter)

All numbers below come directly from executing the interactive notebook [`notebooks/rl/gspo_tutorial.ipynb`](../../notebooks/rl/gspo_tutorial.ipynb) on CPU:

| Experiment | Token Ratio Std (GRPO) | Seq Ratio Std (GSPO) | Std Reduction | Extra Metric |
| --- | ---: | ---: | ---: | --- |
| Controlled cancelling jitter (`G=8, T=16`) | `0.2799` | `0.037475` | **7.5×** | GRPO wide clip frac `[0.8, 1.2]`: `0.562` vs GSPO seq clip frac `[1-3e-4, 1+4e-4]`: `0.125` |
| `TinySparseMoELM` (`41,344` params, 4E top-2, 20 steps, `0.07s`) | `0.0622` | `0.0211` | **2.94×** | Mean expert top-2 flip rate: `36.0%` |

![Static Diagnostic Plot of GSPO vs GRPO Volatility on TinySparseMoELM](assets/rl_gspo_diagnostics.png)
*Figure 3: Left — ratio standard deviation across 20 real CPU optimization steps of `TinySparseMoELM` with injected MoE routing jitter (`0.35`). Right — single rollout `0` comparing 16 noisy per-token ratios against the smooth GSPO sequence ratio `s_0 = 1.0032`.*

---

## Try the Interactive Notebook

Open [`notebooks/rl/gspo_tutorial.ipynb`](../../notebooks/rl/gspo_tutorial.ipynb) to step through the math, run the real Helion classes, train `TinySparseMoELM` in under a second on CPU, and regenerate the Helion Solar GIF animation and diagnostic plots.

---

## Honest Limits & Open Work

- **No 7B GPU RLVR run yet:** These measurements validate the algorithm and variance reduction on CPU synthetic/tiny-MoE benchmarks. Full `helion_7b_moe_e17_looped_k1_8` post-training requires a pretrained/SFT checkpoint (`init_from`), an online rollout engine, and a task verifier loop.
- **No dynamic routing replay comparison yet:** `moe_e17_looped_k1_8.yaml` already supports `route_replay: true`; comparing GSPO alone vs GSPO + Routing Replay on real reasoning benchmarks remains future work.
- **Pre-existing unrelated `mypy` errors:** `src/helion/nn/layers/looping/loop_conditioner.py` has 4 pre-existing `mypy` errors unrelated to GSPO; all 6 new/modified GSPO files pass `mypy` and `ruff` with zero errors.
