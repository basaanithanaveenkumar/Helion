# Verifiable & Hybrid Rewards in Helion: Strict Binary ORM, Sandboxed Code, and Rubric GenRM

## Why

When you train a Large Language Model (LLM) with Reinforcement Learning (RL), the model optimizes whatever number your reward function returns. If you give partial credit—for example, `0.6` for a math answer that "looks close" or code that "almost compiles"—the policy quickly discovers shortcuts that farm partial credit without actually solving the problem. In RL, that failure mode is called **reward hacking**.

At the same time, not every task has a single right answer. Open-ended chat, creative writing, and safety refusals cannot be checked with a unit test or an algebra parser. If you force them into exact-match grading, good answers get `0.0`. If you optimize an imperfect judge too aggressively without a leash, the model drifts into weird, sycophantic phrasing.

## What

This change adds Helion's **Verifiable & Hybrid Rewards** subsystem (`src/helion/rl/`) and a companion diagnostic metric (`verifier_telemetry`), routing each rollout to the right kind of reward:

- **Verifiable domains (`math`, `code`, `format`)** go strictly to deterministic **Outcome Reward Model (ORM)** verifiers returning only `0.0` or `1.0`, paired with `recommended_kl_beta = 0.0` (no Kullback-Leibler divergence leash needed against exact ground-truth checks).
- **Open-ended domains (`chat`, `creative`, `safety`)** go to a pluggable **Generative Reward Model (GenRM)** rubric scorer returning a weighted score clamped to `[0.0, 1.0]`, paired with `recommended_kl_beta = 0.03` to prevent drifting away from the reference policy.

All **48/48** new unit tests pass on CPU in **0.39 s** (see [Verification](#verification)).

![Helion Hybrid Reward Router architecture diagram](assets/rl_verifiable_hybrid_rewards_diagram.jpg)
*Figure 1 — Notice how the router splits rollouts into two distinct tracks: a teal **Verifiable** branch with strict binary `0.0`/`1.0` rewards (`KL = 0.0`), and an amber **Open-Ended** branch with continuous rubric scoring (`KL = 0.03`). Both converge into GRPO and `verifier_telemetry`.*

---

## Core Ideas from Scratch

### Outcome Reward Model (ORM) vs. Process Reward Model (PRM)

- An **Outcome Reward Model (ORM)** grades only the final result: *did the math answer match `0.5`? Did the unit tests pass?*
- A **Process Reward Model (PRM)** tries to grade every intermediate step. While PRMs can give denser feedback, they are much harder to label accurately and easier to game on long reasoning chains.

For **Reinforcement Learning with Verifiable Rewards (RLVR)**, strict binary ORMs (`0.0` or `1.0`) are the cleanest foundation because a model cannot farm partial credit from a plausible-sounding wrong answer.

### A Tiny Worked Example

Suppose a policy produces two math rollouts for *"Compute 2/4 as a decimal"*:

| Rollout | Extracted `\boxed{...}` | Format valid? | Math match? | Strict ORM reward |
| --- | --- | --- | --- | --- |
| `<think>2 divided by 4 is 1/2.</think> \boxed{\frac{2}{4}}` | `\frac{2}{4}` | Yes (`1.0`) | Yes (`Fraction(1, 2) == Fraction(1, 2)`) | **`1.0`** |
| `The answer is \boxed{0.5}.` (missing `<think>`) | `0.5` | No (`0.0`) | Yes | **`0.0`** (blocked by format gate) |
| `<think>Guessing 0.49.</think> \boxed{0.49}` | `0.49` | Yes (`1.0`) | No | **`0.0`** (no partial credit) |

### Key Acronyms Expanded

- **RL**: Reinforcement Learning
- **LLM**: Large Language Model
- **ORM**: Outcome Reward Model
- **PRM**: Process Reward Model
- **RLVR**: Reinforcement Learning with Verifiable Rewards
- **GRPO**: Group Relative Policy Optimization
- **GenRM**: Generative Reward Model
- **AST**: Abstract Syntax Tree
- **KL**: Kullback–Leibler divergence

---

## Components Added

1. **`HybridRewardConfig`** (`src/helion/rl/config/hybrid_reward_config.py`): Frozen strict Pydantic config (`extra="forbid"`) rejecting booleans for numeric fields, validating positive finite `code_timeout_sec` (default `2.0`), non-negative finite `open_ended_kl_beta` (default `0.03`), and positive `rubric_weights` (default `{"helpfulness": 0.4, "safety": 0.4, "clarity": 0.2}`).
2. **`MathSymbolicReward`** (`src/helion/rl/rewards/math_symbolic_reward.py`): Extracts the last balanced `\boxed{...}` group (handling nested and escaped braces without fragile `[^}]*` regexes), expands nested `\frac{a}{b}`, and evaluates arithmetic through `ast.parse(..., mode="eval")` with exact `fractions.Fraction` math and an exponent cap (`max_exponent=100`). Zero `eval()` or `exec()`.
3. **`CodeExecutionReward`** (`src/helion/rl/rewards/code_execution_reward.py`): Extracts the first fenced Python block (or raw text) and executes candidate code plus unit-test assertions in a fresh `tempfile.TemporaryDirectory()` via `subprocess.run([sys.executable, "-I", script_path], ..., env={"PATH": ...}, timeout=self.timeout_sec)`. Returns `1.0` iff exit code `== 0`, else `0.0`.
4. **`FormatValidatorReward`** (`src/helion/rl/rewards/format_validator_reward.py`): Verifies a single ordered `<think>...</think>` block (optionally non-empty) followed by a valid `"boxed"`, `"answer_tag"`, or `"tool_call_json"` payload.
5. **`RubricJudgeReward`** (`src/helion/rl/rewards/rubric_judge_reward.py`): Weighted rubric scorer supporting any callable `judge_fn(prompt, response, rubrics) -> dict[str, float]`, with a deterministic zero-network fallback heuristic for offline tests and tutorials. Every criterion is clamped to `[0.0, 1.0]`.
6. **`HybridRewardRouter`** (`src/helion/rl/rewards/hybrid_reward_router.py`): Dispatches `math`, `code`, and `format` to binary ORMs (`is_verifiable=True`, `recommended_kl_beta=0.0`, with format gating on `math` when `require_format=True`) and `chat`, `creative`, and `safety` to `RubricJudgeReward` (`is_verifiable=False`, `recommended_kl_beta=open_ended_kl_beta`).
7. **`VerifierTelemetryMetric`** (`src/helion/metrics/diagnostics/verifier_telemetry_metric.py`): Registered under `@METRICS.register("verifier_telemetry")`, reporting `verifier/reward_mean`, `verifier/pass_rate`, `verifier/format_rate`, `verifier/verifiable_fraction`, and `verifier/kl_beta_mean` (returning `{}` when keys are absent).
8. **Stage 4 Config**: `configs/training/rl/helion_7b_hybrid_alignment_rl.yaml`, referencing `configs/models/helion_7b/dense_looped_k1_8.yaml`.

### Safe Arithmetic AST Evaluation (Excerpt)

```python
def _eval_node(self, node: ast.AST) -> Number:
    """Safely evaluate a restricted arithmetic AST node without ``eval()``."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        if isinstance(node.value, bool):
            raise ValueError("Boolean constants are not allowed.")
        return Fraction(str(node.value))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        operand = self._eval_node(node.operand)
        return operand if isinstance(node.op, ast.UAdd) else -operand
    if isinstance(node, ast.BinOp):
        return self._eval_binop(node)
    raise ValueError(f"Unsupported AST node: {type(node).__name__}")
```

---

## Interactive Tutorial Notebook

Explore every class step by step in [verifiable_hybrid_rewards_tutorial.ipynb](../../notebooks/rl/verifiable_hybrid_rewards_tutorial.ipynb), which walks through:
- Math equivalence (`\frac{2}{4} == 0.5`), nested braces, and injection rejection.
- Live isolated Python code pass / assertion-fail / syntax-error / timeout checks.
- Format gating on `<think>...</think>` and `<tool_call>` JSON payloads.
- A tiny (`19,075`-parameter) CPU policy comparing partial-credit gaming vs. strict binary ORM.
- A Helion Solar looping animation and diagnostic curve plot.

![Helion Hybrid Reward Router live rollout trace animation](assets/rl_verifiable_hybrid_rewards_animation.gif)
*Figure 2 — Notice how verifiable rollouts receive strictly `0.00` or `1.00` with `KL = 0.00`, while open-ended chat/safety rollouts receive continuous rubric scores with `KL = 0.03`.*

![Reward hacking vs. strict binary ORM curves](assets/rl_verifiable_hybrid_rewards_curves.png)
*Figure 3 — Notice the amber curve (`Partial-Credit: P(lazy hack)`) converging to `1.000` (reward hacking), whereas the teal curve (`Strict Binary ORM: P(verified)`) converges to `1.000` on the true verified answer.*

---

## Verification

| Check | Result |
| --- | --- |
| Blind unit tests (7 mirrored files) | `48 passed in 0.39s` |
| AST file-length limit (`<= 200` lines) | `7/7 OK` (max `165` lines) |
| AST function-length limit (`<= 40` lines) | `7/7 OK` (max `32` lines) |

---

## Honest Limits & Open Security Notes

- **Lightweight local code isolation only**: `CodeExecutionReward` runs `python -I` in a fresh temporary directory with a stripped `env` (`PATH` only) and a hard timeout. That is **not** a container, seccomp filter, or microVM sandbox—do **not** execute untrusted internet-sourced model completions on a production host without OS-level isolation (e.g., gVisor, Firecracker, or locked-down Docker).
- **Math scope**: The AST evaluator handles rational/float arithmetic and nested `\frac{a}{b}`. Full computer algebra (symbolic calculus, trigonometric identities, multi-variable equations) is intentionally out of scope for the zero-dependency verifier.
- **Offline fallback judge**: The default heuristic in `RubricJudgeReward` is strictly for offline testing and tutorials. Real Stage 4 open-ended alignment should plug in a trained GenRM or judge callable via `judge_fn`.
