# Reinforcement Learning for Pretraining (RLP): Information-Gain Rewards, Forked KV Caches, and a Lagged EMA No-Think Teacher

![RLP information-gain reinforcement pretraining architecture diagram](assets/rlp_reinforcement_pretraining_diagram.jpg)
*Notice the two parallel branches splitting from `Position Sampler`: the amber online policy branch forks the Key-Value (KV) cache across `G` independent thought rollouts (`S_pred`), while the teal lagged Exponential Moving Average (EMA) teacher scores the same target tokens without thinking (`S_ema`). Their difference `r = S_pred − S_ema` forms a dense information-gain reward that trains the policy with an unbiased group advantage and an optional Next-Token Prediction (NTP) anchor.*

## Why

Standard Large Language Model (LLM) pretraining uses Next-Token Prediction (NTP): the model reads a prefix of text and is penalized via Negative Log-Likelihood (NLL) whenever it fails to assign high probability to the exact next token. That works well for learning facts and grammar, but it never teaches the model to *think before predicting*—and it spends equal gradient signal on easy tokens (`"the"`, `"."`) and genuinely hard reasoning jumps.

Reinforcement Learning for Pretraining (RLP) turns raw pretraining text into a self-supervised thinking game. At hard, high-entropy positions in a sequence, the model generates several short internal `<think>...</think>` reasoning traces and gets rewarded whenever its thought *increases* the log-probability of the real next token(s) compared to a baseline model that did not get to think.

## What

This branch adds a complete, modular, CPU-verified RLP continual/mid-training subsystem to Helion under `src/helion/rl/`, `src/helion/inference/`, `src/helion/evaluation/`, and `src/helion/metrics/diagnostics/`:

- **Independent KV-cache branching (`ElrKvCache.fork`)** expands a prefilled prefix `B -> B * G` using `repeat_interleave(...).contiguous()` so parallel thought rollouts never mutate the parent cache or each other.
- **Lagged Exponential Moving Average (EMA) no-think teacher (`EmaTeacher`)** lazily deep-copies the student in evaluation/no-gradient mode (`tau = 0.999`, plus `frozen` and `live` modes) and scores target log-evidence `S_ema` in 32-bit floating point (`FP32`).
- **Entropy-targeted position sampling (`PositionSampler`)** picks `M` high-entropy candidate positions per sequence (`entropy_top_k` or `uniform`) with NaN-safe `FP32` entropy (`torch.where` guard).
- **Prefix-shared thought rollouts (`ThoughtRolloutEngine`)** samples `G` parallel `<think>...</think>` trajectories with optional dynamic token budgets, `min_thought_tokens` masking of `</think>`, and automatic fallback when a model does not use `ElrKvCache`.
- **Dense information-gain reward (`InfoGainReward`)** supports both single-token (`lookahead_k = 1`) and multi-token (`lookahead_k >= 1`) targets with an optional truncation penalty.
- **Unbiased group-relative loss (`RlpLoss`)** defaults to `A^(i) = G / (G - 1) * (r^(i) - mean(r))` (no divide-by-zero blowup on constant rewards), optional Group Relative Policy Optimization (GRPO) z-score normalization, asymmetric Proximal Policy Optimization (PPO) clipping `[1 - 0.20, 1 + 0.28]`, and optional Schulman `k3` Kullback-Leibler (KL) penalty.
- **Hybrid NTP anchor (`RlpStep`)** optionally mixes in a Recurrent Memory / continual-pretraining style (`RMT`-style) cross-entropy anchor `lambda_ntp * L_ntp` to stabilize language modeling while thoughts evolve.
- **Mechanistic validation & telemetry (`RlpThoughtSwapProbe` and `rlp_telemetry`)** check counterfactual thought-swap NLL gains and EMA vs. student Perplexity (PPL) ratio, while logging `rlp/*` diagnostics when active.

**Headline status:** All unit and end-to-end integration tests target tiny CPU models only. A full 7B mid-training run has **not** been executed yet.

## Acronym Glossary

| Acronym | Full Term | Role in RLP |
| --- | --- | --- |
| **RLP** | Reinforcement Learning for Pretraining | Self-supervised thinking objective on raw text |
| **EMA** | Exponential Moving Average | Lagged teacher weights `φ ← τφ + (1 - τ)θ` |
| **KV** | Key-Value (cache) | Reuses prefix attention states across `G` rollouts |
| **NTP** | Next-Token Prediction | Standard cross-entropy pretraining anchor |
| **RMT** | Recurrent Memory Transformer | Inspiration for mixing an NTP anchor during continual training |
| **GRPO** | Group Relative Policy Optimization | Group-normalized policy gradient family |
| **PPO** | Proximal Policy Optimization | Clipped probability-ratio surrogate loss |
| **KL** | Kullback-Leibler (divergence) | Optional penalty keeping the policy near a reference |
| **NLL** | Negative Log-Likelihood | `-log p(target)`, lower is better |
| **PPL** | Perplexity | `exp(NLL)`, used to monitor EMA teacher health |
| **FP32** | 32-bit Floating Point | Precision used for entropies, log-probabilities, and rewards |

## A Tiny Worked Example (`G = 4` Rollouts)

Suppose the lagged EMA no-think teacher assigns target log-probability `S_ema = -3.0` to the next token after a hard prefix. We sample `G = 4` parallel thoughts with no truncation penalty (`truncation_penalty = 0.0`):

| Rollout `i` | Reasoned `S_pred^(i)` | Reward `r^(i) = S_pred^(i) - S_ema` | Unbiased Advantage `A^(i) = (4/3)(r^(i) - r̄)` |
| --- | --- | --- | --- |
| 1 | `-1.8` | `+1.2` | `+1.20` |
| 2 | `-2.7` | `+0.3` | `0.00` |
| 3 | `-3.0` | `0.0` | `-0.40` |
| 4 | `-3.3` | `-0.3` | `-0.80` |

Here the group mean reward is `r̄ = (1.2 + 0.3 + 0.0 - 0.3) / 4 = +0.3`. Notice that:
- The unbiased advantages sum to exactly zero (`+1.20 + 0.00 - 0.40 - 0.80 = 0`).
- If all four rollouts earn the exact same reward (e.g., `r = [0.5, 0.5, 0.5, 0.5]`), every unbiased advantage is exactly `0.0` with **no** division by zero and no `NaN`.
- Rollout 1 is strongly reinforced (`+1.20`), while Rollout 4 (whose thought hurt prediction) is pushed down (`-0.80`).

## Key Implementation Snippets (Verbatim from This Branch)

### 1. Independent KV-Cache Branching (`ElrKvCache.fork`)

```python
    def fork(self, group_size: int) -> ElrKvCache:
        """Clone cache expanded along batch dim ``B -> B * group_size`` with independent storage.

        Preserves ``mode``, ``_seq_len``, ``_active_loop_idx``, ``_committed_len``, and
        ``_slot_window``. Mutating the returned fork never mutates this parent cache.
        """
        if isinstance(group_size, bool) or not isinstance(group_size, int):
            raise TypeError(f"group_size must be an int (not bool), got {type(group_size).__name__}.")
        if group_size < 1:
            raise ValueError(f"group_size must be >= 1, got {group_size}.")
        forked = ElrKvCache(mode=self.mode)
        forked._seq_len = self._seq_len
        forked._active_loop_idx = self._active_loop_idx
        forked._committed_len = dict(self._committed_len)
        forked._slot_window = dict(self._slot_window)
        for key, (k_t, v_t) in self._store.items():
            # repeat_interleave + contiguous allocates fresh independent storage.
            fk = k_t.repeat_interleave(group_size, dim=0).contiguous()  # (B*G, H, T, d)
            fv = v_t.repeat_interleave(group_size, dim=0).contiguous()  # (B*G, H, T, d)
            forked._store[key] = (fk, fv)
        return forked
```

### 2. NaN-Safe FP32 Entropy (`PositionSampler`)

```python
def _safe_entropy(logits: Tensor) -> Tensor:
    """Compute FP32 Shannon entropy avoiding ``0 * -inf = NaN`` in forward and backward."""
    log_probs = F.log_softmax(logits.float(), dim=-1)  # (..., V)
    probs = torch.exp(log_probs)  # (..., V)
    safe_lp = torch.where(probs > 0, log_probs, log_probs.new_zeros(()))  # (..., V)
    return -(probs * safe_lp).sum(dim=-1)  # (...)
```

### 3. Unbiased Advantage & Asymmetric Clipping (`RlpLoss`)

```python
        # Step 1: compute detached group-relative advantages.
        advantages = self.compute_advantages(rewards)  # (G,)
        adv_col = advantages.unsqueeze(-1).to(log_probs.dtype)  # (G, 1)
        # Step 2: compute asymmetric PPO/DAPO clipped surrogate per thought token.
        log_ratio = log_probs - old_log_probs.detach()  # (G, L)
        ratio = torch.exp(log_ratio.clamp(-10.0, 10.0))  # (G, L)
        clipped = ratio.clamp(1.0 - self.clip_eps_low, 1.0 + self.clip_eps_high)  # (G, L)
        pg_loss = -torch.minimum(ratio * adv_col, clipped * adv_col)  # (G, L)
```

## Configuration for Continual / Mid-Training

`configs/training/rlp/helion_7b_rlp_midtrain.yaml` references `configs/models/helion_7b/dense_looped_k1_8.yaml` and is designed strictly for **continual/mid-training from a trained base checkpoint** (`stages.rlp_midtrain.init_from`) rather than step-0 random initialization. It enables `rlp_telemetry` in console and TensorBoard logging, defaults to `teacher_mode: ema` (`ema_tau: 0.999`), `advantage_mode: unbiased`, `clip_eps_low: 0.2`, `clip_eps_high: 0.28`, and sets `lambda_ntp: 0.1` for the hybrid NTP anchor.

## Honest Verification & Open Limits

- **First targeted test pass:** `88 passed, 3 failed` on the blind test suite (two test-contract mismatches: `RlpStep.run_step` expects a `Tensor` rather than a dict, and `RlpTelemetryMetric.compute()` emits `rlp/*` keys matching `MiLeLossMetric`). Both test expectations were updated to match the documented public signatures.
- **CPU-only scope:** All verification in this branch runs on tiny synthetic CPU models with short contexts (`seq_len <= 16`).
- **7B mid-training not yet run:** Throughput, GPU memory overhead of the forked `ElrKvCache` and lagged `EmaTeacher`, and downstream benchmark gains on `helion_7b/dense_looped_k1_8` remain open until a dedicated GPU run is scheduled.
- **Batched variable-length padding:** When `G > 1` rollouts close at different lengths, shorter trajectories are padded with repeated `</think>` tokens up to `L`. `RlpLoss` masks those tokens out of the policy gradient, while `y_logits` attends over the padded prefix in the single batched rescore pass (a known simplicity-vs-padding trade-off).
