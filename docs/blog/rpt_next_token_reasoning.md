# Reinforcement Pre-Training (RPT): Next-Token Reasoning with Byte-Boundary Verification

![Reinforcement Pre-Training (RPT) pipeline diagram in Helion Solar style showing the 7-step flow from raw text corpus through proxy top-16 entropy filtering, Table 10 prompt formatting, G=8 on-policy rollouts, byte-boundary prefix matching reward, dynamic zero-variance group filtering, and GRPO update, branching into Table 9 pattern probing and Eq. 5 scaling-law fitting.](assets/rpt_next_token_reasoning_diagram.jpg)

*Notice how every stage sits on a single verifiable loop: the proxy entropy filter skips trivial tokens before spending rollout compute, the byte-boundary reward replaces human labels with exact pretraining text, and the dynamic filter drops zero-variance groups after step 500 so GRPO updates only informative gradients.*

## Why

Standard **Next-Token Prediction (NTP)** trains a language model to imitate the next token in one forward pass. When a token is easy (like predicting `"of"` after `"United States"`), one pass is plenty. When a token is hard (like deciding the next step in a math proof or a subtle fact), a single forward pass has to guess immediately without thinking first.

**Reinforcement Learning with Verifiable Rewards (RLVR)** solves that for curated question-answer datasets, where a checker verifies the final answer. The catch is that RLVR usually needs labeled problems, which run out quickly compared to trillions of raw pretraining tokens.

**Reinforcement Pre-Training (RPT)** (`arXiv:2506.08007v1`, Dong et al., Microsoft Research, June 2025) bridges the two: it turns raw pretraining text itself into a **Reinforcement Learning (RL)** environment with verifiable rewards. The model is asked to think inside `<think>...</think>` tags, predict the next token(s) inside `\boxed{...}`, and receive a binary reward if its prediction matches the true continuation along a valid token boundary.

## What

This change adds the modular Helion RPT subsystem (zero new dependencies, zero edits to base model weights or pretrain configs):

- `RptConfig` (`StrictModel` with Table 5 defaults and bool-rejecting numeric validators)
- `RptPromptFormatter` (Appendix D Table 10 templates `v0`–`v6` and balanced-brace `\boxed{...}` parser)
- `PrefixMatchReward` (Eq. 3 byte-boundary prefix matching plus `first_token`, `dense`, and `conditional_dense`)
- `ProxyEntropyFilter` (safe **32-bit Floating-Point (FP32)** top-16 Shannon entropy filter and easy/medium/hard splits)
- `DynamicSamplingFilter` (**Decoupled Clip and Dynamic Sampling Policy Optimization (DAPO)**-style zero-variance group filter gated at `step >= 500`)
- `RptStep` (on-policy **Group Relative Policy Optimization (GRPO)** step reusing `GrpoLoss`, optional entropy bonus, safe skip when all groups are dropped)
- `RptPatternAnalyzer` (Table 9 reasoning-pattern probe across 6 categories)
- `RptScalingLawFitter` (Eq. 5 pure-PyTorch fitter for $P(C) = A / C^\alpha + P^*$)
- `RptTelemetryMetric` (`@METRICS.register("rpt_telemetry")`, outputting `rpt/*` diagnostics and returning `{}` when absent)
- `configs/training/rlp/helion_7b_rpt_next_token_reasoning.yaml` (continual/mid-training config targeting `helion_7b/dense_looped_k1_8`)

**Headline verification (CPU unit tests only):** **81 / 81** new blind unit tests pass in **1.51s**. A full 7B RPT training run has **not** been executed yet.

## Tiny Worked Example

### 1. Byte-Boundary Prefix Matching (Eq. 3)

Suppose the ground-truth continuation tokens from a **Byte-Pair Encoding (BPE)** tokenizer are:

```text
gt_tokens = ["inter", "national"]
```

In **8-bit Unicode Transformation Format (UTF-8)** bytes:
- `"inter"` has length 5
- `"national"` has length 8
- Concatenated bytes: `b"international"` (length 13)
- Valid cumulative token byte-boundary set: `L_gt = {5, 13}`

| Model prediction | Prefix of `b"international"`? | Byte length in `{5, 13}`? | `prefix_match` | `dense` | `conditional_dense` |
| --- | --- | --- | --- | --- | --- |
| `"inter"` | Yes | Yes (`5`) | **1.0** | `5/13` | `5/13` |
| `"international"` | Yes | Yes (`13`) | **1.0** | `1.0` | `1.0` |
| `"int"` (mid-token!) | Yes | **No** (`3`) | **0.0** | `3/13` | **0.0** |
| `"interx"` | **No** | No | **0.0** | `5/13` | **0.0** |

The byte-boundary check stops the model from gaming the reward by predicting a single trivial letter like `"i"`.

### 2. Balanced-Brace `\boxed{...}` Extraction

A naive regex like `r"\\boxed\{([^}]*)\}"` breaks on math expressions such as `\boxed{\frac{1}{2}}`, returning only `\frac{1`. Helion tracks brace depth explicitly and reads only after the last `</think>` tag:

- Input: `<think>draft \boxed{wrong}</think> final \boxed{\frac{1}{2}}`
- Output: `("\\frac{1}{2}", True)`

### 3. Dynamic Zero-Variance Group Filter

When all $G = 8$ rollouts in a group get the exact same reward (all `1.0` or all `0.0`), the GRPO advantage `(r - mean) / (std + eps)` is zero, so the group carries no policy-gradient signal. Before `step = 500`, `DynamicSamplingFilter` stays inactive and keeps every group. From `step >= 500`, any group with `max(r) - min(r) <= 1e-8` is dropped; if an entire batch is dropped, `RptStep` skips `backward()` and `optimizer.step()` and reports `rpt_skipped_step = 1.0`.

## Key Implementation Snippets

Verbatim balanced-brace reader from `src/helion/rl/policies/rpt_prompt_formatter.py`:

```python
def _extract_balanced_after(text: str, start_idx: int) -> tuple[str | None, int]:
    """Read balanced braces starting at ``start_idx`` right after ``\\boxed{``."""
    depth = 1
    idx = start_idx
    length = len(text)
    while idx < length and depth > 0:
        char = text[idx]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
        idx += 1
    if depth != 0:
        return None, length
    return text[start_idx : idx - 1], idx
```

Verbatim safe FP32 top-`k` Shannon entropy calculation from `src/helion/rl/policies/proxy_entropy_filter.py` (**Kullback-Leibler (KL)** penalty defaults to `0.0` in Table 5):

```python
        # Step 1: cast to float32 and keep the top-k candidate logits per position.
        k = min(self.top_k, logits.shape[-1])
        logits_fp32 = logits.float()  # (B, T, V)
        topk_vals, _ = torch.topk(logits_fp32, k=k, dim=-1)  # (B, T, k)
        # Step 2: compute normalized log-probs and safe Shannon entropy (avoid 0 * -inf NaN).
        log_probs = F.log_softmax(topk_vals, dim=-1)  # (B, T, k)
        probs = log_probs.exp()  # (B, T, k)
        safe_lp = torch.where(probs > 0, log_probs, log_probs.new_zeros(()))  # (B, T, k)
        entropies = -(probs * safe_lp).sum(dim=-1)  # (B, T)
```

Notice the `torch.where(probs > 0, log_probs, log_probs.new_zeros(()))` guard before `probs * safe_lp`: it prevents `0 * -inf = NaN` in both the forward pass and the backward pass when logits contain `-inf`.

## Verification & Honest Limits

| Check | Result |
| --- | --- |
| Targeted blind RPT unit tests (`pytest`) | **81 passed in 1.51s** |
| New dependencies added | **0** (pure PyTorch + stdlib `math`) |
| Existing base model / pretrain checkpoint keys changed | **0** |
| Live 7B RPT rollout + GRPO run | **Not yet executed** |

**What is still open:**
- End-to-end **Graphics Processing Unit (GPU)** rollout generation wiring (connecting the Helion KV-cache/inference loop to `RptStep` and a real corpus stream) is not part of this foundational module PR.
- `RptScalingLawFitter` uses pure PyTorch grid-search plus Adam variable projection on synthetic or logged curves; real scaling-law exponents for Helion 7B remain unmeasured until an RPT run completes.
- `RptPatternAnalyzer` uses Table 9 keyword matching, which is transparent and fast but can miss implicit paraphrases of reflection or deduction.
