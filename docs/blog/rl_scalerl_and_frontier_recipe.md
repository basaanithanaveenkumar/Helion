# ScaleRL & the 5-Stage Convergent Frontier Post-Training Recipe

> **Interactive Tutorial:** Run the CPU notebook [`notebooks/rl/scalerl_frontier_recipe_tutorial.ipynb`](https://github.com/basaanithanaveenkumar/Helion/blob/feat/rl-scalerl-frontier-recipe/notebooks/rl/scalerl_frontier_recipe_tutorial.ipynb) to step through the 5-stage orchestrator, fit synthetic scaling curves, and regenerate the plots below.

![ScaleRL & 5-Stage Convergent Frontier Post-Training](assets/rl_scalerl_frontier_diagram.jpg)

## Why

Training a base Large Language Model (**LLM**) only predicts the next token from web, code, and math text. Turning it into a reliable reasoning and tool-using assistant requires **post-training** — mostly Reinforcement Learning (**RL**). Two practical problems hurt teams running RL post-training today:

1. **Blind compute budgets:** small early RL runs can look flat or noisy, making it hard to tell whether an algorithm will plateau early or keep climbing with more compute.
2. **Conflicting stage objectives:** pushing math reasoning with a heavy Kullback–Leibler (**KL**) divergence penalty chokes exploration, while removing KL anchors during helpfulness alignment causes style drift and forgets earlier skills.

## What

This post adds the **ScaleRL** sigmoidal scaling-law fitter (`arXiv:2510.13786`, Khatri et al., 2025) and a **5-stage convergent frontier post-training orchestrator** to Helion, with zero new dependencies (pure PyTorch and Pydantic):

- **`ScaleRlConfig`**: validated configuration for fit hyperparameters, the 5 stage names, and per-stage KL bounds (`rlvr_max_kl_coeff = 0.01`, `alignment_kl_beta = 0.03`).
- **`ScaleRlFitter`**: pure-PyTorch fitter for the S-shaped pass-rate law $R(C) = R_0 + \frac{A - R_0}{1 + (C_{\text{mid}} / C)^B}$ with multi-algorithm ranking.
- **`FrontierStageOrchestrator`**: enforces exact stage ordering, checkpoint handoff manifests, and KL policy guards across all five stages.
- **`ScaleRlTelemetryMetric`** (`@METRICS.register("scale_rl_telemetry")`): config-driven diagnostic metric emitting `scale_rl/*` averages (returning `{}` when absent).
- **7B Blueprint Config**: `configs/training/rl/helion_7b_frontier_5stage_blueprint.yaml` referencing `configs/models/helion_7b/dense_looped_k1_8.yaml`.

On our synthetic 3-algorithm CPU demo (`12` compute points per curve), `ScaleRlFitter` recovered each curve's asymptotic ceiling $A$ and midpoint $C_{\text{mid}}$ cleanly with pure PyTorch optimization.

## Acronyms Explained

- **SFT**: Supervised Fine-Tuning — teaches output formatting (such as `<think>...</think>`) on curated examples.
- **RLVR**: Reinforcement Learning with Verifiable Rewards — optimizes tasks like math and code checked by automated graders.
- **GRPO**: Group Relative Policy Optimization — scores a group of rollouts per prompt relative to each other without a critic model.
- **KL**: Kullback–Leibler divergence — measures how far the trained policy drifts from the reference checkpoint.
- **OPD**: On-Policy Distillation — consolidates specialist teacher checkpoints back into a single deployable model.

## How ScaleRL Works (With a Worked Example)

ScaleRL models benchmark pass rate $R(C)$ as a smooth S-curve against RL compute $C$:

$$R(C) = R_0 + \frac{A - R_0}{1 + (C_{\text{mid}} / C)^B}$$

Imagine a model starts after **Cold-Start SFT** at $R_0 = 0.18$ (`18%`), approaches a ceiling $A = 0.78$ (`78%`), reaches halfway at $C_{\text{mid}} = 36$ compute units, and has steepness $B = 1.0$:

- At $C = 36$: $(36 / 36)^1 = 1$, so $R(36) = 0.18 + \frac{0.60}{2} = 0.48$ (exact midpoint).
- At $C = 360$: $(36 / 360)^1 = 0.1$, so $R(360) = 0.18 + \frac{0.60}{1.1} \approx 0.725$ (`72.5%`).
- As $C \to \infty$: $(C_{\text{mid}} / C)^B \to 0$, so $R(C) \to A = 0.78$.

Comparing two RL recipes by their fitted $A$ and $C_{\text{mid}}$ lets you spot an algorithm that starts slightly slower yet converges to a **much higher ceiling**.

```python
from helion.evaluation.scale_rl_fitter import ScaleRlFitter
from helion.rl.config.scale_rl_config import ScaleRlConfig

config = ScaleRlConfig()
fitter = ScaleRlFitter(config)
fit = fitter.fit(compute_obs, pass_rates)
# fit -> {"r0": ..., "asymptote_a": ..., "c_mid": ..., "slope_b": ..., "r_squared": ..., "mse": ...}
```

## The 5-Stage Convergent Frontier Recipe

```text
Stage 1            Stage 2             Stage 3               Stage 4              Stage 5
cold_start_sft --> online_rlvr ------> multiturn_agentic --> hybrid_alignment --> opd_consolidation
(format seeds)     (KL <= 0.01)        (tool rollouts)       (KL anchor 0.03)     (single checkpoint)
```

`FrontierStageOrchestrator` guards every transition so pipelines cannot skip stages, lose checkpoint lineage, or accidentally run reasoning RL with an excessive KL penalty:

```python
from helion.rl.pipelines.frontier_stage_orchestrator import FrontierStageOrchestrator

orch = FrontierStageOrchestrator(config)
orch.begin_stage("cold_start_sft")
sft_manifest = orch.complete_stage("cold_start_sft", "outputs/posttrain/01_sft")

# Fails with ValueError if kl_coeff > config.rlvr_max_kl_coeff (0.01)
orch.begin_stage("online_rlvr", input_manifest=sft_manifest, kl_coeff=0.005)
```

## Synthetic CPU Results & Looping Animation

![ScaleRL Sigmoidal Fits Across Three Synthetic RL Algorithms](assets/rl_scalerl_frontier_curves.png)
*Notice how each algorithm flattens toward its own horizontal dotted asymptote $A$. A higher-ceiling recipe wins as compute grows even when early compute looks similar.*

![ScaleRL Scaling Trajectory Animation](assets/rl_scalerl_frontier_animation.gif)
*Looping animation tracking the three fitted S-curves across log-scale RL compute and the five frontier post-training stages.*

| Algorithm | $R_0$ | Ceiling $A$ | $C_{\text{mid}}$ | Slope $B$ | $R^2$ | MSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `scalerl_recipe` | `0.183` | `0.782` | `36.2` | `1.073` | `0.9993` | `0.000035` |
| `grpo_baseline` | `0.176` | `0.681` | `58.7` | `0.906` | `0.9978` | `0.000060` |
| `tight_kl_rl` | `0.187` | `0.525` | `38.2` | `0.942` | `0.9993` | `0.000010` |

*Exact CPU fit outputs reproduced by executing `notebooks/rl/scalerl_frontier_recipe_tutorial.ipynb` (`1.280s` total on CPU).*

## Honest Limits

- All scaling curves and stage checkpoints in this PR are **synthetic CPU demonstrations**, not measured 7B GPU post-training runs.
- `ScaleRlFitter` uses pure PyTorch `Adam` in `float64` (no `scipy` dependency). On very flat or extremely noisy data with fewer than 6 points, parameter identifiability for $A$ and $C_{\text{mid}}$ degrades.
- `FrontierStageOrchestrator` validates stage ordering, handoff manifests, and KL policy caps; distributed rollout workers and online preference trainers remain separate components.
