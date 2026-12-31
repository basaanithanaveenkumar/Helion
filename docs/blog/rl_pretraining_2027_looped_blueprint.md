# The 2027 Staged RL-Pretraining & Looped-LM Blueprint in Helion

![Helion 7B: 2027 Staged RL-Pretraining & Looped-LM Blueprint](assets/rl_pretraining_2027_looped_blueprint_diagram.jpg)

*What to notice: The diagram reads left to right as four independent, composable stages. Amber cards handle data and optimization scheduling (Stage 1 and Stage 3), while teal cards shape the looped model's internal geometry and latent exploration (Stage 2 and Stage 4). Every stage feeds its diagnostics into the single `loop_rpt_telemetry` metric strip at the bottom.*

## Why

Standard Large Language Model (LLM) pretraining predicts the next token with Next-Token Prediction (NTP), and only later applies Reinforcement Learning (RL) during post-training. When you combine RL with a **looped** (recurrent-depth) Transformer—a model that runs a shared block of layers multiple times before answering—three failure modes appear:

1. **Forgetting the input while looping:** After several iterations of a shared layer block, the hidden state can drift away from the original token embedding.
2. **Exit-gate collapse:** A learned early-exit gate can collapse onto a single loop depth, starving the other depths of gradient signal and triggering `0 * -inf = NaN` inside entropy calculations.
3. **Interfering RL and NTP updates:** Stepping the optimizer sequentially on RL and then NTP (or vice versa) updates parameters from different snapshots, causing gradients to fight each other instead of averaging cleanly.

This blueprint puts four published ideas together inside Helion as small, standalone, opt-in building blocks—so you can test each idea independently on top of `helion_7b/dense_looped_k1_8` before committing a full 7B GPU run.

## What

We added **12 registry- and config-driven modules** under `src/helion/` plus a 4-stage reference config (`configs/training/rlp/helion_7b_loop_rpt_blueprint.yaml`):

- **Stage 1 — Thinking Augmented Pre-training (TPT):** `TptThoughtFormatter` (`tpt_thought_formatter`) inserts `<think>...</think>` blocks offline with seeded probability and `append`/`prefix` placement.
- **Stage 2 — Closing the Loop (`arXiv:2610.00673`):** `ScalarInputReinjection` (`scalar_input_reinjection`), `ExitGateKlLoss` (`exit_gate_kl_loss`), and `SmoothedExitLoss` (`smoothed_exit_loss`) stabilize looped depth with a learned scalar blend, a Kullback-Leibler (KL) exit prior, and a uniform probability floor.
- **Stage 3 — RL Excursions (`arXiv:2606.04272`):** `RlExcursionConfig` and `ParallelExcursionStep` compute RL and NTP gradients at the **exact same parameter snapshot** $\theta_t$ and apply one weighted average update.
- **Stage 4 — LoopRPT (`arXiv:2603.19714`):** `LoopRptConfig`, `LatentNoiseExplorer`, `LatentEmaTeacher`, `LoopRptLoss`, `LoopRptStep`, and `LoopRptTelemetryMetric` (`loop_rpt_telemetry`) run latent-space Reinforcement Pre-Training (RPT) with isotropic Gaussian exploration, an Exponential Moving Average (EMA) teacher baseline, unbiased group-relative advantages, asymmetric clipping, and a NaN-safe exit-entropy bonus.

**Headline verification result (CPU only):** All **119 new blind unit tests pass in 0.92 s** alongside the full existing test suite, with zero changes to existing 7B model weights, checkpoints, or Supervised Fine-Tuning (SFT) / pretraining configs.

---

## Acronyms Used in This Post

- **LLM:** Large Language Model
- **NTP:** Next-Token Prediction (standard language-modeling cross-entropy loss)
- **SFT:** Supervised Fine-Tuning
- **RL:** Reinforcement Learning
- **RPT:** Reinforcement Pre-Training (rewarding better prediction during pretraining)
- **LoopRPT:** Looped-model Reinforcement Pre-Training (`arXiv:2603.19714`)
- **TPT:** Thinking Augmented Pre-training (offline `<think>...</think>` data augmentation)
- **ELR:** Entry-Loop-Refinement (Helion's recurrent-depth conditioning family)
- **KL:** Kullback-Leibler divergence (measures how far one probability distribution is from a target prior)
- **EMA:** Exponential Moving Average (a slow-moving shadow copy of model weights)
- **RNG:** Random Number Generator
- **FP32:** 32-bit Floating Point precision (used inside loss/entropy math to avoid underflow)

---

## Stage 1: TPT Offline Thought Augmentation

Instead of asking a model to invent reasoning tokens from scratch during online RL, Thinking Augmented Pre-training (TPT) injects pre-generated `<think>...</think>` reasoning traces directly into the offline dataset. Because this runs inside the data preprocessor, it adds **zero runtime overhead** to the training loop.

- **Placement:** `append` places the thought block after the text (`text\n<think>...</think>`); `prefix` places it before (`<think>...</think>\ntext`).
- **Safety:** Empty, `None`, or whitespace-only thoughts are skipped untouched.
- **Determinism:** A seeded `random.Random(seed)` controls `augment_prob` in `[0.0, 1.0]`.

```python
    def format(self, text: str, thought: str | None = None) -> str:
        """Return ``text`` augmented with ``{thought_start}{thought}{thought_end}``."""
        if thought is None or not thought.strip():
            return text
        if self.augment_prob <= 0.0:
            return text
        if self.augment_prob < 1.0 and self._rng.random() >= self.augment_prob:
            return text
        block = f"{self.thought_start}{thought.strip()}{self.thought_end}"
        if not text:
            return block
        if self.placement == "prefix":
            return f"{block}\n{text}"
        return f"{text}\n{block}"
```

---

## Stage 2: Closing the Loop (`arXiv:2610.00673`)

### 2a. Scalar Input Reinjection

When a shared Transformer block runs repeatedly, `ScalarInputReinjection` blends the fixed original embedding $e$ (`input`) back into the recurrent state $h_{t-1}$ (`state`) using a single learned scalar weight $w = \sigma(\text{logit}) \in (0, 1)$:

$$z_t = w \cdot e + (1 - w) \cdot h_{t-1}$$

**Tiny worked example:** Suppose `init_weight = 0.5` ($\text{logit} = 0$, so $w = 0.5$), `input = [2.0, 4.0]`, and `state = [0.0, 2.0]`:

- `input_term = 0.5 * [2.0, 4.0] = [1.0, 2.0]`
- `state_term = 0.5 * [0.0, 2.0] = [0.0, 1.0]`
- `output = [1.0, 3.0]`

```python
    def forward(self, state: Tensor, input: Tensor) -> Tensor:  # noqa: A002
        """Blend fixed ``input`` and recurrent ``state`` with scalar weight ``w``."""
        # Step 1: map scalar logit into (0, 1) and match state dtype/device.
        w = torch.sigmoid(self.weight_logit).to(dtype=state.dtype, device=state.device)  # ()
        # Step 2: compute convex combination w * input + (1 - w) * state.
        input_term = w * input  # (B, T, D)
        state_term = (1.0 - w) * state  # (B, T, D)
        output = input_term + state_term  # (B, T, D)
        return output  # (B, T, D)
```

### 2b. Smoothed Exit Loss

To stop the exit gate from starving unused loop depths, `SmoothedExitLoss` mixes the learned exit distribution $q_{\text{exit}}$ with a uniform floor of $\epsilon / K$ (default $\epsilon = 0.05$):

$$\tilde{q} = (1 - \epsilon)\, q_{\text{exit}} + \frac{\epsilon}{K}$$

**Tiny worked example:** With $K = 4$ loops, $\epsilon = 0.05$, and a completely collapsed one-hot gate $q_{\text{exit}} = [1.0, 0.0, 0.0, 0.0]$:

- Uniform floor per loop: $\epsilon / K = 0.05 / 4 = 0.0125$
- Smoothed weights: $\tilde{q} = [0.9625, 0.0125, 0.0125, 0.0125]$
- Every loop depth still receives at least **1.25%** of the gradient signal (`min_exit_prob = 0.0125`).

### 2c. Exit-Gate KL Penalty & NaN-Safe Entropy

`ExitGateKlLoss` adds $\beta \cdot \mathrm{KL}(q_{\text{exit}} \| p_{\text{prior}})$ (default $\beta = 0.15$, supporting both `"uniform"` and truncated `"geometric"` priors).

To avoid `0 * -inf = NaN` in both the forward and backward passes when an exit probability is exactly `0.0`, all entropy and KL modules compute log-probabilities inside FP32 and mask zeros with `torch.where` **before** multiplying:

```python
        # Step 2: compute NaN-safe log-probabilities and entropy (zero where prob == 0).
        log_probs = probs.clamp_min(self.eps).log()  # (B, T, K)
        safe_lp = torch.where(probs > 0, log_probs, log_probs.new_zeros(()))  # (B, T, K)
        entropy_tok = -(probs * safe_lp).sum(dim=-1)  # (B, T)
```

---

## Stage 3: RL Excursions (`arXiv:2606.04272`)

In `ParallelExcursionStep`, we want to combine an RL loss and an NTP loss without letting one update corrupt the parameter snapshot seen by the other.

**Tiny worked example:** At step $t$ with weights $\theta_t$, `rl_weight = 0.5`, and `ntp_weight = 0.5`:

1. Clear `.grad`, run `rl_loss.backward()`, and **stash** each parameter's detached gradient $g_{\text{RL}}(\theta_t)$ without calling `optimizer.step()`.
2. Clear `.grad` again, run `ntp_loss.backward()` at the **exact same** $\theta_t$ to obtain $g_{\text{NTP}}(\theta_t)$.
3. Write $0.5\, g_{\text{RL}}(\theta_t) + 0.5\, g_{\text{NTP}}(\theta_t)$ back into `param.grad`, clip gradient norms, and take **one** optimizer step.

If a parameter is touched by only one branch (for example, an exit gate touched only by RL), it still receives its weighted gradient cleanly without crashing or dropping signal. The step also reports `excursion_grad_cosine` so you can monitor whether RL and NTP agree (`+1.0`), are orthogonal (`0.0`), or pull in opposite directions (`-1.0`).

---

## Stage 4: LoopRPT Latent RL (`arXiv:2603.19714`)

Instead of sampling discrete text tokens to explore reasoning paths, `LoopRPT` explores directly in **continuous latent space**:

1. **EMA Teacher Baseline:** `LatentEmaTeacher` keeps a lazy, no-grad shadow copy $\phi \leftarrow \tau \phi + (1 - \tau)\theta$ (default $\tau = 0.999$) to score the baseline log-evidence without extra training code.
2. **Latent Gaussian Exploration:** `LatentNoiseExplorer` draws $G = 8$ perturbed trajectories $\tilde{h}^{(i)} = h + \sigma \epsilon^{(i)}$ with deterministic seeding and exact isotropic Gaussian `log_prob`.
3. **Unbiased Group-Relative Advantage:** `LoopRptLoss` computes detached unbiased advantages along the group axis:
   $$A^{(i)} = \frac{G}{G - 1}\left(r^{(i)} - \bar{r}\right)$$
4. **Asymmetric Clipping + Safe Exit Entropy:** Uses asymmetric ratio clipping (`clip_eps_low = 0.2`, `clip_eps_high = 0.28`) and subtracts $\alpha H(q_{\text{exit}})$ using the same `torch.where` NaN-safe entropy math.
5. **Telemetry:** `LoopRptTelemetryMetric` (`loop_rpt_telemetry`) accumulates `loop_rpt/loss`, `loop_rpt/info_gain_mean`, `loop_rpt/exit_entropy`, `loop_rpt/exit_kl`, `loop_rpt/expected_loops`, and `loop_rpt/positive_gain_rate` whenever present—and returns `{}` cleanly when inactive.

```python
    def compute_advantages(self, rewards: Tensor) -> Tensor:
        """Compute detached unbiased group-relative advantage ``G/(G-1) * (r - mean(r))``."""
        if rewards.ndim < 1 or rewards.shape[0] < 2:
            raise ValueError(
                f"Expected rewards with group size G >= 2 on dim 0, got {tuple(rewards.shape)}."
            )
        group_size = float(rewards.shape[0])
        scale = group_size / (group_size - 1.0)
        mean_r = rewards.float().mean(dim=0, keepdim=True)  # (1, ...)
        centered = rewards.float() - mean_r  # (G, ...)
        return (scale * centered).detach()  # (G, ...)
```

---

## Verification & Honest Limits

| Check | Result |
| --- | --- |
| New blind unit tests (12 suites) | **119 passed** on CPU (`0.92 s`) |
| Exact same-snapshot guarantee (`ParallelExcursionStep`) | Verified bit-for-bit identical parameters across RL & NTP callbacks |
| Exact one-hot zero-prob NaN safety (`ExitGateKlLoss`, `SmoothedExitLoss`, `LoopRptLoss`) | Finite forward **and** backward gradients verified |
| Layer boundary & registry contracts | All `LAYERS`, `LOSSES`, `PROCESSORS`, and `METRICS` obey `PortSpec` and never import `training/` or `rl/` |

**What is not yet measured:** Every test here ran on tiny synthetic CPU models. We have **not** yet run a full 4-stage `helion_7b` GPU training run, measured wall-clock throughput overhead of `G = 8` latent rollouts at 7B scale, or compared downstream reasoning benchmarks against the NTP-only baseline. Those remain open experiments before promoting this blueprint from reference config to default pretraining.
