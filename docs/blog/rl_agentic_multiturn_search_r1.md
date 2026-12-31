# Multi-Turn Agentic RL (Search-R1) with Observation Loss Masking

## Why

Single-turn Reinforcement Learning from Verifiable Rewards (RLVR) teaches a Large Language Model (LLM) to reason and answer in one shot. Real assistants, however, often need to **call a search tool**, inspect what comes back, decide whether to search again, and only then produce a final answer.

If you naively apply a policy-gradient loss across the entire multi-turn transcript, something breaks: the model gets pushed to increase or decrease the probability of **`<tool_response>` tokens written by the external search engine**, not by the model itself. That wastes gradient signal and corrupts the policy.

## What

This post adds Helion's **Search-R1** (Jin et al., 2025, `arXiv:2503.09516`) multi-turn agentic Reinforcement Learning (RL) loop with **exact observation loss masking**, a **deterministic local TF-IDF (Term Frequency–Inverse Document Frequency) corpus search environment**, and a **beginner-friendly interactive notebook**:

- `AgenticRlConfig` (`src/helion/rl/config/agentic_rl_config.py`): strict Pydantic config (`group_size=8`, `max_turns=6`, `mask_observation_tokens=True`, asymmetric clip bounds `clip_eps_low=0.2`, `clip_eps_high=0.28`, `kl_coeff=0.0`).
- `AgentEnvironment` & `SearchToolEnvironment` (`src/helion/rl/policies/`): abstract turn-based contract and offline deterministic TF-IDF corpus search tool (zero network).
- `MultiturnRolloutCollector` (`src/helion/rl/policies/multiturn_rollout_collector.py`): collects `G` interleaved multi-turn episodes with explicit `loss_mask = 1.0` on assistant tokens and `0.0` on `<tool_response>` observations.
- `AgenticLoss` (`src/helion/rl/algorithms/agentic_loss.py`): critic-free asymmetric clipped Group Relative Policy Optimization (GRPO) surrogate strictly masked by `loss_mask`.
- `AgenticRlStep` (`src/helion/rl/pipelines/agentic_rl_step.py`): single-step orchestrator emitting `agentic_*` telemetry.
- `AgenticTelemetryMetric` (`src/helion/metrics/diagnostics/agentic_telemetry_metric.py`): registered under `METRICS` as `"agentic_telemetry"`.
- Stage 3 config: `configs/training/rl/helion_7b_agentic_multiturn.yaml` (referencing `configs/models/helion_7b/dense_looped_k1_8.yaml`).
- Interactive tutorial: `notebooks/rl/agentic_multiturn_rl_tutorial.ipynb` (5 executed code cells, 0 errors).

**Headline CPU measurements (reproduced in the tutorial notebook):**
- **Observation gradient leakage:** `0.00000000e+00` exact zero max `|grad|` on `<tool_response>` tokens (`mask = 0.0`), vs `3.59051004e-02` mean `|grad|` on model-generated action tokens (`mask = 1.0`).
- **Tiny CPU policy (`19,075` params, 40 GRPO steps):** success rate climbed from **`0.850`** (steps 1–5) to **`1.000`** (steps 36–40), with mean turns `1.9906`, tool-call rate `0.9906`, and observation-masked fraction `0.3715`.
- **Blind unit tests:** `64 passed in 0.85s` across all 7 mirrored test modules.

![Search-R1 Multi-Turn Agentic RL Architecture](assets/rl_agentic_multiturn_diagram.jpg)
*Figure 1 — Notice the dashed amber Tool Environment box (`mask = 0`): retrieved `<tool_response>` text loops back as context for the next turn, while gradients during the masked GRPO update flow exclusively into teal `mask = 1` model tokens.*

## Worked Multi-Turn Token-Masking Example

Consider one 2-turn episode asking: *"How many special tokens are reserved in Helion's SuperBPE tokenizer?"*

```text
[0] PROMPT      | mask=0.0 (GRAD=ZERO  ) | How many special tokens are reserved in Helion's SuperBPE tokenizer?
[1] ASSISTANT   | mask=1.0 (GRAD=ACTIVE) | <think>Let me search for Helion tokenizer special tokens.</think> <tool_call>SuperBPE special tokens</tool_call>
[2] OBSERVATION | mask=0.0 (GRAD=ZERO  ) | <tool_response> [Helion Tokenizer] Helion uses a 64k SuperBPE byte-level tokenizer with 256 reserved special tokens. </tool_response>
[3] ASSISTANT   | mask=1.0 (GRAD=ACTIVE) | <think>The search result says 256 reserved special tokens.</think> <answer>256</answer>
```

The verifier awards `1.0` for matching `"256"`. In this episode, `obs_masked_frac = 0.444` (nearly half of all non-prompt tokens came from the tool response and are strictly masked out of the loss).

![Search-R1 Multi-Turn Token Stream Animation](assets/rl_agentic_multiturn_animation.gif)
*Figure 2 — Looping token-by-token view of a single Search-R1 episode. Teal solid tokens (`mask=1`) receive policy gradients; amber dashed `<tool_response>` tokens (`mask=0`) receive exact zero gradient.*

## Core Loss Implementation

`AgenticLoss.forward()` follows four numbered steps so any reader can verify observation masking at a glance:

```python
# Step 1: compute detached group-relative advantages.
advantages = self.compute_advantages(rewards).unsqueeze(-1)  # (G, 1)
# Step 2: compute asymmetric clipped policy ratio objective.
log_ratio = log_probs - old_log_probs.detach()  # (G, T)
ratio = torch.exp(log_ratio.clamp(-10.0, 10.0))  # (G, T)
clipped = ratio.clamp(1.0 - self.clip_eps_low, 1.0 + self.clip_eps_high)  # (G, T)
pg_loss = -torch.minimum(ratio * advantages, clipped * advantages)  # (G, T)
# Step 3: add optional unbiased Schulman k3 KL penalty.
kl = torch.zeros_like(pg_loss)  # (G, T)
if ref_log_probs is not None and self.kl_coeff > 0.0:
    delta = (ref_log_probs.detach() - log_probs).clamp(-10.0, 10.0)  # (G, T)
    kl = torch.exp(delta) - delta - 1.0  # (G, T)
per_token = pg_loss + self.kl_coeff * kl  # (G, T)
# Step 4: strictly mask by loss_mask so masked tokens receive exact zero gradient.
mask = loss_mask.to(dtype=per_token.dtype, device=per_token.device)  # (G, T)
denom = mask.sum().clamp_min(1.0)  # ()
loss = (per_token * mask).sum() / denom  # ()
mean_kl = (kl * mask).sum() / denom  # ()
```

Asymmetric clipping (`[1 - 0.2, 1 + 0.28]`) allows slightly larger upward probability moves on rare correct tool-calling trajectories while keeping downward updates bounded. Setting `kl_coeff = 0.0` by default matches Search-R1's reference-free option; when enabled, the unbiased Schulman `k3` estimator (`exp(delta) - delta - 1`) is also masked by `loss_mask`.

## CPU Learning Curve

![Tiny CPU Policy Multi-Turn Agentic RL Stats](assets/rl_agentic_multiturn_stats.png)
*Figure 3 — Success rate, tool-call rate, and observation-masked fraction across 40 CPU GRPO steps with the 19,075-parameter tutorial policy.*

## Honest Limits & Open Work

- **Local corpus only:** `SearchToolEnvironment` uses an in-memory deterministic TF-IDF index with zero network access. No live web search or Docker code-execution sandbox has been run yet.
- **CPU toy policy only:** The notebook demonstrates mechanics with a `19,075`-parameter discrete macro-action policy on CPU. Full `helion_7b` multi-turn RL rollouts on GPU remain unrun.
- **Whitespace mask statistics:** `MultiturnRolloutCollector.obs_masked_frac` uses lightweight whitespace word counts for model-agnostic telemetry; exact token-ID masking happens downstream on the `(G, T)` `loss_mask` tensor passed to `AgenticLoss`.
