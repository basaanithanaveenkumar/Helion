# Dynamic Loop-Depth (`k`) Loss Weighting in Helion

## Why

In a looped language model like Helion's **ELR** (Enhanced Looped Reasoning) 7B architecture, every optimizer step mixes microbatches executed at different recurrent loop depths — for example, `k = 1` pass through the shared core alongside `k = 2`, `4`, `6`, or `8` passes. By default, every microbatch gets the same valid-token loss weight (`1.0`). That means a heavy `k = 8` pass (which spends far more compute refining intermediate reasoning states) receives the exact same gradient weight as a fast `k = 1` pass.

If you want to push more learning signal into deeper recurrent passes without modifying model weights, checkpoint keys, or validation curves, you need a way to scale each microbatch's backward loss by its loop depth `k` while keeping logged **CE** (Cross-Entropy) loss, **PPL** (Perplexity), and **BPB** (Bits-Per-Byte) completely unscaled so metrics remain directly comparable across runs.

## What

Helion now adds opt-in **Dynamic Loop-Depth (`k`) Loss Weighting**, disabled by default (`enabled: false`) in `configs/training/pretrain/helion_7b/dense_looped_k1_8_fp8_rtx6000.yaml`:

- **4 configurable weighting modes** in `LoopDepthWeightedLoss` (`@LOSSES.register("loop_depth_weighted_loss")`):
  - `proportional` (default): `k = 1 -> 1.0`, deeper passes add `step_increment * k` (`k = 2 -> 1.2`, `k = 4 -> 1.4`, `k = 6 -> 1.6`, **`k = 8 -> 1.8`**).
  - `linear_offset`: `base_weight + step_increment * (k - 1)` (`k = 1 -> 1.0`, `k = 2 -> 1.1`, `k = 8 -> 1.7`).
  - `endpoint`: linear ramp from `base_weight` at `k = 1` to `base_weight + max_bonus` at `k = k_max` (`1.0` to `1.8`).
  - `custom_map`: explicit dictionary lookup (`{1: 1.0, 4: 1.5, 8: 2.0}`), failing fast with `KeyError` on unmapped depths.
- **Bit-exact default-off parity:** when `enabled: false`, `0.000e+00` difference vs baseline on loss, `main_loss`, `z_loss`, gradient norm, and parameters, with **zero** changes under `src/helion/nn/` or checkpoint keys.
- **Unscaled quality metrics:** `main_loss`, `total_nll`, `perplexity`, `perplexity_by_loop`, and `bits_per_byte` always read raw unscaled **NLL** (Negative Log-Likelihood), while TensorBoard tracks `loop_depth_loss_weight/mean` and `loop_depth_loss_weight/max` every 25 steps when enabled.

![Dynamic Loop-Depth (k) Loss Weighting](assets/dynamic_loop_depth_loss_weighting_diagram.jpg)
*Notice two things in the figure: on the left, `proportional` steps directly from `1.0` at `k = 1` to `1.2` at `k = 2` and reaches `1.8` at `k = 8`, whereas `linear_offset` ends at `1.7` and `endpoint` draws a straight line from `1.0` to `1.8`; on the right, `StepRunner` splits `per_token_loss` so quality metrics stay unscaled on the teal path while only the backward gradient gets multiplied by `w(k)` on the amber path.*

## A Tiny Worked Example

Suppose one optimizer step has four equal-length microbatches running at `k = 1, 2, 4, 8`, and each produces a raw cross-entropy loss of `2.0`.

1. **Default (`enabled: false`):** weights are `[1.0, 1.0, 1.0, 1.0]`. Total gradient contribution from `k = 8` relative to `k = 1` is `1.0×`.
2. **Proportional (`base_weight: 1.0`, `step_increment: 0.10`, `normalize_across_step: false`):** weights are `[1.0, 1.2, 1.4, 1.8]`. The `k = 8` microbatch gets **`1.8×`** the gradient weight of `k = 1`, while the average logged `main_loss` stays strictly `2.0`.
3. **With `normalize_across_step: true`:** raw weights sum to `5.4`, so mean is `1.35`. Dividing each weight by `1.35` gives `[0.7407, 0.8889, 1.0370, 1.3333]`. The ratio between `k = 8` and `k = 1` stays **exactly `1.8×`**, while the step's effective weighted mean multiplier stays `1.0` so the global gradient scale does not drift.

## Weighting Modes Compared (`base_weight=1.0`, `step_increment=0.10`, `max_bonus=0.80`, `k_max=8`)

| Loop depth `k` | `proportional` | `linear_offset` | `endpoint` | `custom_map` example |
| --- | --- | --- | --- | --- |
| `k = 1` | `1.000` | `1.000` | `1.000` | `1.000` |
| `k = 2` | `1.200` | `1.100` | `1.114` | user-defined |
| `k = 4` | `1.400` | `1.300` | `1.343` | user-defined |
| `k = 6` | `1.600` | `1.500` | `1.571` | user-defined |
| `k = 8` | **`1.800`** | `1.700` | **`1.800`** | user-defined |

## How It Is Wired in Code

### 1. Validated config (`configs/training/pretrain/helion_7b/dense_looped_k1_8_fp8_rtx6000.yaml`)

```yaml
  # Dynamic loop-depth (k) loss weighting (off by default; set enabled: true to activate).
  loop_depth_loss_weight:
    enabled: false
    mode: proportional
    base_weight: 1.0
    step_increment: 0.10
    max_bonus: 0.80
    custom_weights: null
    normalize_across_step: false
    scale_aux_losses: false
```

`LoopDepthLossWeightConfig` inherits from `StrictModel` (so unknown keys and post-init mutation fail immediately), rejects `NaN`/`Inf` floats, and enforces positive integer (non-boolean) keys for `custom_weights`.

### 2. Registered loss combinator (`LoopDepthWeightedLoss`)

```python
@LOSSES.register("loop_depth_weighted_loss")
class LoopDepthWeightedLoss(nn.Module):
    def weight_for_k(self, k: int, k_max: int | None = None) -> float:
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError(f"Loop depth k must be an int >= 1 (not bool), got {k!r}.")
        if self.mode == "proportional":
            # k=1 stays at base_weight; deeper passes add step_increment * k (k=8 -> 1.8).
            return self.base_weight if k == 1 else self.base_weight + self.step_increment * k
        if self.mode == "linear_offset":
            return self.base_weight + self.step_increment * (k - 1)
        if self.mode == "endpoint":
            if k_max is None or isinstance(k_max, bool) or k_max < 1:
                raise ValueError(f"endpoint mode requires k_max >= 1, got {k_max!r}.")
            if k > k_max:
                raise ValueError(f"Loop depth k={k} exceeds k_max={k_max}.")
            if k_max == 1:
                return self.base_weight
            return self.base_weight + self.max_bonus * (k - 1) / (k_max - 1)
        ...
```

### 3. Per-microbatch scaling without extra GPU syncs (`StepRunner`)

Because `StepRunner` executes `.backward()` inside each microbatch, we compute all Python float weights **once per optimizer step** before entering the microbatch loop:

```python
def _resolve_depth_weights(
    self, micro_loops: list[int | None], token_weights: list[float]
) -> tuple[list[float], dict[str, float]]:
    if self.loop_depth_loss is None or any(k is None for k in micro_loops):
        return [1.0] * len(micro_loops), {}
    depths = [int(k) for k in micro_loops if k is not None]
    k_max = int(getattr(self.model, "max_loops", max(depths)))
    depth_weights = self.loop_depth_loss.compute_weights(
        depths, k_max=k_max, sample_weights=token_weights
    )
    mean_w = sum(tw * dw for tw, dw in zip(token_weights, depth_weights, strict=True))
    return depth_weights, {
        "loop_depth_loss_weight": mean_w,
        "loop_depth_loss_weight_max": max(depth_weights),
    }
```

When `scale_aux_losses: false` (default), only `ce_out["loss"]` is multiplied by `depth_weight` before adding `z_loss`, **MTP** (Multi-Token Prediction) loss, **MoE** (Mixture of Experts) balance loss, and ponder loss. When `scale_aux_losses: true`, the full sum `total_loss` is multiplied by `depth_weight` right before `.backward()`. In both cases, `ce_out["per_token_loss"]`, `main_loss`, `total_nll`, and `z_val` remain strictly unscaled.

### 4. Telemetry (`LoopDepthLossWeightMetric`)

Registered in `METRICS` under `loop_depth_loss_weight` and enabled in `configs/metrics/pretrain.yaml` with `log_console: false`, `log_tensorboard: true`, `every_n_steps: 25`. When weighting is disabled, `batch_outputs` omits both keys and the metric emits `{}` (zero noise in **TB** / TensorBoard). When enabled, it logs `loop_depth_loss_weight/mean` and `loop_depth_loss_weight/max`.

## Honest Limits and Tradeoffs

- **No 7B perplexity ablation yet:** this change ships the verified infrastructure, unit/integration tests, and config wiring off by default. It does **not** yet claim a measured validation-loss improvement on the 6.79B run.
- **Relative gradient shift against `k = 1`:** with `normalize_across_step: false`, raising `k = 8` to `1.8×` increases the overall gradient magnitude before clipping; with `normalize_across_step: true`, it preserves average scale by down-weighting `k = 1` (e.g., `0.74×`). Watch `perplexity/k1` whenever turning this on.
- **Fixed `nn/` and checkpoint compatibility:** the loss operates entirely inside `StepRunner`, so checkpoints saved with `enabled: false` load strictly into `enabled: true` runs and vice versa.
