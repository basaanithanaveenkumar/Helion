# Online RL Pipelines from Scratch in Pure PyTorch: PPO and GRPO

## Why

Supervised Fine-Tuning (**SFT**) teaches a language model to imitate human or teacher responses token by token, but imitation alone cannot reward getting the *final answer* right when many reasoning paths are valid. Online **Reinforcement Learning** (**RL**) solves this by letting the model generate its own answers (rollouts), scoring them with a reward function, and nudging probabilities toward higher-reward trajectories.

Most open-source stacks rely on heavy wrappers like `trl`, `transformers`, or `peft`, which hide causal shifts, clipping rules, and memory layout — and cannot run Helion's looped `k=1..8` **ELR** / **MoE** `GraphModule` natively.

## What

We built **two complete, pure-PyTorch online RL pipelines** — **PPO** (Proximal Policy Optimization with a learned critic + **GAE**) and **GRPO** (Group Relative Policy Optimization, extending Helion's existing `GrpoLoss` / `GrpoConfig` / `RlvrStep`) — with step-by-step, one-operation-per-line code and tensor shape comments on every line:

- **12 modular pure-PyTorch files** (`36–170` lines each, 1 class/file, `0` `trl`/`transformers` dependencies).
- **Shared `RolloutSampler`:** pure-PyTorch autoregressive sampling (`temperature`, `top_p`, `stop_token_ids`), returning exact causally shifted `response_mask` and `old_log_probs`.
- **PPO Actor-Critic (`helion-ppo`):** `ValueHead`, reverse-time `compute_gae`, clipped policy + value losses, entropy bonus, Schulman k3 KL penalty, `PpoMetrics`, `PpoStep`, `PpoRunner`.
- **GRPO Critic-Free (`helion-grpo`):** extends `GrpoConfig` backward-compatibly and wraps `RlvrStep` with group rollouts (`G` completions/prompt), `ExactMatchReward`, frozen $\pi_{\text{ref}}$, `GrpoMetrics`, and `GrpoRunner`.
- **Commercial-clean defaults:** both `configs/training/ppo/` and `configs/training/grpo/` default to `configs/data/mixes/rlvr_commercial_clean.yaml` (`allow_teacher_tos: false`).

![Helion Online RL Pipelines: PPO vs GRPO](assets/ppo_and_grpo_from_scratch_diagram.jpg)
*Figure 1 — Helion's two pure-PyTorch online RL pipelines side-by-side. Notice how PPO trains a learned `ValueHead` critic to compute per-token GAE advantages, whereas GRPO drops the critic completely and normalizes outcome rewards across a group of `G` completions per prompt.*

![Helion Commercial-Permissive Post-Training & RL Showcase](assets/helion_impact_posttrain_rl.mp4)
*Silent 30s showcase (1920×1080 @ 60fps): 2.0s kinetic intro + 26.0s impact (`291` commercial-permissive YAMLs, `0` license traps, `40/15/45` balance, critic-free pure-PyTorch GRPO).*

![Helion Post-Training & RL Bar Comparison](assets/helion_impact_posttrain_rl_bars.gif)
*Looping standalone bar comparison (1280×720 @ 30fps, white-and-crimson editorial standard).*

---

## Starting from Scratch: Tiny Worked Examples

### 1. PPO + GAE (Generalized Advantage Estimation)

Suppose the critic predicts token values $V_0 = 0.2, V_1 = 0.5$ over a 2-token response, and the model receives reward $r_0 = 0.0, r_1 = 1.0$ (only at the final token), with $\gamma = 1.0$ and $\lambda = 0.95$:

- **At $t = 1$ (last token):**
  $$\delta_1 = r_1 + 0 - V_1 = 1.0 - 0.5 = +0.5 \implies A_1 = +0.5$$
- **At $t = 0$ (earlier token):**
  $$\delta_0 = r_0 + \gamma V_1 - V_0 = 0.0 + 0.5 - 0.2 = +0.3$$
  $$A_0 = \delta_0 + \gamma \lambda A_1 = 0.3 + 0.95(0.5) = +0.775$$
- **Critic targets:** `returns = A + V` → `[0.975, 1.0]`.

PPO then optimizes the **clipped surrogate** $-\min(r_t A_t, \text{clip}(r_t, 1-\varepsilon, 1+\varepsilon) A_t)$, where $r_t = \exp(\log \pi_\theta - \log \pi_{\text{old}})$, plus a clipped value loss so neither the actor nor the critic jumps too far in one step.

### 2. GRPO (Group Relative Policy Optimization)

Instead of training a critic network (which nearly doubles optimizer/activation memory), GRPO generates $G$ completions for the **same** prompt (e.g., $G = 4$) and scores them with a verifier (`ExactMatchReward`):

- Rewards: $r = [1.0, 0.0, 1.0, 0.0]$
- Group mean: $\bar{r} = 0.5$, std: $\sigma = 0.5$
- Group-relative advantages: $A_i = (r_i - \bar{r}) / (\sigma + \varepsilon) = [+1.0, -1.0, +1.0, -1.0]$

Correct completions are pushed up; incorrect completions are pushed down — with **zero critic parameters**.

---

## Architecture & Module Map

| Component | Path | Lines | Role |
| :--- | :--- | ---: | :--- |
| `ValueHead` | `src/helion/nn/blocks/heads/value_head.py` | 36 | `@BLOCKS.register("value_head")`, `(B, T, D) → (B, T)` |
| `RolloutSampler` | `src/helion/rl/policies/rollout_sampler.py` | 170 | Autoregressive sampler + causal log-prob helper |
| `PpoConfig` | `src/helion/rl/config/ppo_config.py` | 61 | Strict YAML config (`_StrictSafeLoader`) |
| `GrpoConfig` | `src/helion/rl/config/grpo_config.py` | 80 | Backward-compatible optional pipeline fields + `from_yaml` |
| `PpoLoss` | `src/helion/losses/objectives/ppo_loss.py` | 152 | `@LOSSES.register("ppo_loss")`, GAE + clip + value + KL |
| `PpoMetrics` | `src/helion/metrics/quality/ppo_metrics.py` | 52 | `@METRICS.register("ppo_metrics")`, 7 `ppo/*` scalars |
| `GrpoMetrics` | `src/helion/metrics/quality/grpo_metrics.py` | 50 | `@METRICS.register("grpo_metrics")`, 5 `grpo/*` scalars |
| `PpoStep` | `src/helion/rl/pipelines/ppo_step.py` | 166 | Multi-epoch clipped actor-critic update |
| `PpoRunner` | `src/helion/rl/pipelines/ppo_runner.py` | 161 | Online PPO loop, `train.log`, TensorBoard, save/resume |
| `GrpoRunner` | `src/helion/rl/pipelines/grpo_runner.py` | 158 | Online GRPO loop wrapping `RlvrStep` |
| `helion-ppo` | `src/helion/cli/ppo.py` | 133 | Thin CLI wired to `RlStreamMixer` + `ExceptionHandler` |
| `helion-grpo` | `src/helion/cli/grpo.py` | 124 | Thin CLI wired to `RlStreamMixer` + `ExceptionHandler` |

---

## Verification & Honest Limits

- **Static checks:** `ruff check` (`0` errors) and `mypy --follow-imports=silent` across all 12 files (`0` errors).
- **Tests:** Verified with Section 10 blind tests (`tests/nn/blocks/heads/test_value_head.py`, `test_ppo_loss.py`, `test_ppo_metrics.py`, `test_grpo_metrics.py`, `test_rollout_sampler.py`, `test_ppo_pipeline.py`, `test_grpo_pipeline.py`) and Section 11 independent cold review (`NO BLOCKERS/MAJORS`).
- **Honest Limits:**
  1. Verified offline on CPU with deterministic small causal LMs — **no live 7B GPU RLVR rollout run yet**.
  2. `RolloutSampler` recomputes full-sequence logits per generated token (no KV-cache yet); ideal for offline tests and short rollouts, with KV-cache decoding as a natural future speedup.
  3. `tests/training/engine/test_hf_run_syncer.py::test_push_once_spawns_separate_cpu_subprocess` is a pre-existing failure on `origin/main` (`5d19f21`) left untouched outside scope.
