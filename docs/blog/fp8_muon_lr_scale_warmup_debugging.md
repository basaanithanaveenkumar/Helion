# Debugging a Live 7B FP8 Divergence: WSD LR Clobbering, Zero Warmup & Whole-Stage Gradient Death

## Why

When our first live 8-bit floating-point (**FP8**) pretraining run of **Helion 7B Dense Looped** (`6.785B` parameters, 56 layers, sequence length `8,192`) launched on a single **NVIDIA RTX PRO 6000 Blackwell** (96 GB **VRAM**, video random-access memory, compute capability **SM120**), the first 8 steps blew up immediately:

- **Loss spiked** from `11.23` → `22.10` → **`55.68`** → `38.69` → `29.39`.
- **Gradient norm jumped** from `14.65` → `158.46` → **`260.30`**.
- **75% of the model stopped receiving gradients:** `zero_g` jumped from `0.00` (steps 1–4) to **`0.248`** (exact `66 / 266` FP8 layers dead at steps 5–6) and then **`0.752`** (exact `200 / 266` dead at steps 7–8).

It looked like an FP8 hardware bug or an 8-bit optimizer bug — **it was neither.** A 16-bit brain floating-point (**BF16**) run with full 32-bit floating-point (**FP32**) Muon would have crashed in the exact same way.

## What

Our initial-window `[FP8 Debug]` monitor caught the divergence on step 2 and led us to **three separate bugs** fixed in [PR #122](https://github.com/basaanithanaveenkumar/Helion/pull/122):

1. **LR clobbering (`50×` too high):** `WsdSchedule.step()` (Warmup-Stable-Decay learning-rate schedule) overwrote the AdamW group's learning rate (**LR**, `0.0003`) with Muon's LR (`0.015`) on step 1 because it expected an `lr_scale` key that neither `MuonBuilder` nor `Muon8BitBuilder` set.
2. **Zero warmup on rolling-cache runs:** With `max_steps: null` and no explicit `warmup_steps`, `WsdSchedule` silently set `warmup_end = 0`, hitting random weights with 100% peak LR on step 1. We added `warmup_steps: 2000` across all 55 rolling-cache WSD configs.
3. **Diagnostic blind spots:** `Fp8Diagnostics` printed `tok/s=0` (wrong dictionary key) and did not print active per-group LRs or sample dead-layer names.

**Headline result on the fresh RTX PRO 6000 Blackwell run (steps 7–20):**

- `lr` stayed at an **exact `50:1` ratio** (`5.25e-05 / 1.05e-06` → `1.50e-04 / 3.00e-06`).
- `loss` dropped smoothly **`11.2872 → 11.0575`** (already below uniform random `ln(65,536) = 11.09` at just 1% of peak LR).
- `z_loss` held completely flat at **`1.27e-03`** (exact theoretical baseline `1e-5 × 11.09² ≈ 1.23e-3`).
- `zero_g` stayed **`0.00`** on every step (all `266` FP8 layers alive), `elr_w` stayed flat at **`0.115`**, VRAM held at **`57.7 / 85.9 GiB`**, and steady throughput measured **`2,972 tok/s`**.

---

## Was FP8 or `muon_8bit` to Blame?

**No.** Only the **`266` large hidden `nn.Linear` projections** (general matrix multiplies, or **GEMMs**: `qkv_projection`, `output_projection`, `output_gate`, `gate_up`, and `down`) run in dynamic `rowwise` FP8 (E4M3: 1 sign, 4 exponent, 3 mantissa bits). All **`512` sensitive `nn.Linear` layers** (`embed`, `lm_head`, normalization layers, Elastic-Loop Recurrent — **ELR** — conditioning gates, and Mixture-of-Experts routers) stay in high precision with FP32 master weights.

```mermaid
flowchart LR
    M["Helion 7B Dense Looped (56L, 6.785B params)"] --> F["266 large GEMMs: QKV, Out, Gate, SwiGLU (6.034B)"]
    M --> S["512 sensitive layers: embed, lm_head, RMSNorm, ELR heads (0.751B)"]
    F --> F1["Dynamic rowwise FP8 (E4M3)"]
    F1 --> F2["Muon8Bit (lr = 0.015, lr_scale = 1.0)"]
    S --> S1["High precision (BF16 compute / FP32 masters)"]
    S1 --> S2["AdamW8Bit (lr = 0.0003, lr_scale = 0.02)"]
```

*What to notice: FP8 conversion and Muon8Bit routing match 1-to-1. Sensitive ELR and normalization layers never touch FP8 and receive a `50×` smaller LR via `lr_scale = 0.02`.*

---

## Three Tiny Worked Examples (Why It Blew Up From Scratch)

### 1. Why `lr = 0.015` breaks AdamW even though it works for Muon

Imagine a single weight scalar `w = 0.10` with gradient `g = 0.004`.

- **AdamW** divides the momentum by its running root-mean-square gradient (`m / sqrt(v) ≈ ±1.0`). At `lr = 0.0003`, one step changes `w` by `0.0003 × 1.0 = 0.0003` (gentle). At `lr = 0.015` (**`50×` higher**), one step changes `w` by **`0.015`** — matching the exact `+0.015/step` jump we saw on `elr_w` (`0.111 → 0.132 → 0.151 → 0.206`) in the crashed log.
- **Muon** applies Newton-Schulz orthogonalization to 2D matrices, keeping every token-mixing update spread evenly across all singular directions (`0.015` is calibrated for full-rank hidden matrices, **not** embeddings, `RMSNorm`, or tiny ELR gates).

### 2. Why `grad_clip_norm = 1.0` could NOT save step 1 without warmup

Suppose a hidden matrix gradient `G` explodes to norm `158.46`:

- Global clipping shrinks it by `1 / 158.46`, down to norm `1.0`.
- Inside Muon's Newton-Schulz loop, the very first line computes `work = work / (work.norm() + 1e-7)`.
- Whether the incoming gradient had norm `158.46` or `1.0`, **the orthogonalized update has the exact same size.** Only a small `lr` (linear warmup over `warmup_steps = 2,000`) shrinks Muon's step size at startup.

### 3. Why exact whole stages died (`66/266 = 0.248`, then `200/266 = 0.752`) without NaNs

Root Mean Square Normalization (**RMSNorm**) computes:

```text
mean_sq = mean(x^2)          # in FP32, max finite value is ~3.4e38
inv_rms = rsqrt(mean_sq + eps)
```

Once a wildly updated embedding or gate pushes activations past **`~1e19`**, `x^2` overflows to **`+inf`** in FP32. Then:

- `rsqrt(+inf) = 0.0` (a finite zero — **not** Not-a-Number, **NaN**).
- The stage outputs exact `0.0` in forward and passes exact `0.0` gradient in backward.

On our 56-layer Option C layout (`14` prelude + `28` core + `14` coda = `266` FP8 linears):

- `prelude` = `66` FP8 linears → `66 / 266 = 0.2481` (steps 5–6 logged **`zero_g = 0.248`**).
- `prelude + core` = `66 + 134 = 200` FP8 linears → `200 / 266 = 0.7519` (steps 7–8 logged **`zero_g = 0.752`**).

```mermaid
flowchart TD
    A["WsdSchedule bug #1: AdamW lr overwritten (0.0003 -> 0.015, 50x)"] --> C["Step 1 slams random weights"]
    B["WsdSchedule bug #2: max_steps=null => warmup_end = 0"] --> C
    C --> D["elr_w jumps +0.015/step; gnorm spikes 14.6 -> 260.3"]
    D --> E["Activations exceed ~1e19 -> FP32 x^2 = inf"]
    E --> F["RMSNorm returns rsqrt(inf) = 0.0 (no NaN)"]
    F --> G["Whole-stage death: 66/266 (0.248) -> 200/266 (0.752)"]
```

*What to notice: Nothing became NaN — FP32 overflow inside `x^2` turned `inv_rms` into an exact zero, cleanly silencing first 14 layers and then 42 layers.*

---

## Code Fixes (Exact Before & After)

### Fix 1 — Preserve per-group LR ratios & warn on zero warmup

File: `src/helion/training/schedules/wsd_schedule.py`

**Before (buggy — clobbered AdamW's `0.0003` with `0.015` when `lr_scale` was missing):**

```python
def step(self, optimizer: Optimizer, step: int) -> float:
    """Update optimizer parameter-group learning rates preserving ``lr_scale``."""
    lr = self.get_lr(step)
    for group in optimizer.param_groups:
        group["lr"] = lr * float(group.get("lr_scale", 1.0))
    self.last_step = step + 1
    return lr
```

**After (matches `WarmupCosine.step()` and warns if rolling-cache warmup is `0`):**

```python
# In WsdSchedule.__init__
if total_steps is None and warmup_steps is None and warmup_fraction > 0.0:
    logger.warning(
        "WsdSchedule has total_steps=None and warmup_steps=None with warmup_fraction={}; "
        "warmup will be 0 steps unless schedule.warmup_steps is set explicitly.",
        warmup_fraction,
    )

def step(self, optimizer: Optimizer, step: int) -> float:
    """Update optimizer group LRs, preserving ``lr_scale`` or ``initial_lr`` ratios."""
    lr = self.get_lr(step)
    scale = lr / self.base_lr
    groups = optimizer.param_groups
    for group in groups:
        if "lr_scale" in group:
            group["lr"] = lr * float(group["lr_scale"])
        elif len(groups) == 1 and "initial_lr" not in group:
            group["lr"] = lr
        else:
            initial_lr = float(group.setdefault("initial_lr", float(group["lr"])))
            group["lr"] = initial_lr * scale
    self.last_step = step + 1
    return lr
```

### Fix 2 — Emit explicit `lr_scale` in `Muon8BitBuilder` (and `MuonBuilder`)

File: `src/helion/training/optimizers/muon_8bit_builder.py` (identical `lr_scale` logic added in `muon_builder.py`):

```python
common = {
    "block_size": self.block_size, "use_kahan": self.use_kahan,
    "weight_decay": self.weight_decay,
}
adamw_common = {
    **common, "use_muon": False, "lr": self.adamw_lr,
    "lr_scale": self.adamw_lr / self.lr, "betas": self.betas, "eps": self.eps,
}
groups = []
if muon_params:
    groups.append({
        **common, "params": muon_params, "use_muon": True, "lr": self.lr, "lr_scale": 1.0,
        "momentum": self.momentum, "nesterov": self.nesterov, "ns_steps": self.ns_steps,
    })
if decay_params:
    groups.append({**adamw_common, "params": decay_params})
if nodecay_params:
    groups.append({**adamw_common, "params": nodecay_params, "weight_decay": 0.0})
```

### Fix 3 — Explicit `warmup_steps: 2000` on all 55 rolling-cache WSD configs

File: `configs/training/pretrain/helion_7b/dense_looped_k1_8_fp8_rtx6000.yaml` (and all other 54 `max_steps: null` WSD configs under `helion_{1b,2b,5b,7b,8b,8b_looped}/`; `wsd_micro_anneal.yaml` stays unchanged):

```yaml
  schedule:
    type: wsd
    warmup_fraction: 0.01
    warmup_steps: 2000
    decay_type: minus_sqrt
    decay_fraction: 0.15
    min_lr_ratio: 0.01
```

### Fix 4 — Real `tok/s`, active Muon/AdamW `lr`, and dead-layer sample names

File: `src/helion/training/engine/fp8_diagnostics.py` (with `optimizer=self.optimizer` passed from `src/helion/training/engine/trainer.py`):

```python
def _format_lr(self, batch_out: Mapping[str, Any]) -> str:
    """Format active optimizer LR(s) for diagnostic logging."""
    if self.optimizer is None:
        return f" lr={float(batch_out['lr']):.2e}" if "lr" in batch_out else ""
    groups = self.optimizer.param_groups
    muon_lrs = [float(g["lr"]) for g in groups if g.get("use_muon")]
    other_lrs = [float(g["lr"]) for g in groups if not g.get("use_muon")]
    if muon_lrs and other_lrs:
        return f" lr={muon_lrs[0]:.2e}/{other_lrs[0]:.2e}"
    uniq = list(dict.fromkeys(float(g["lr"]) for g in groups))
    return " lr=" + "/".join(f"{v:.2e}" for v in uniq[:2]) if uniq else ""

@staticmethod
def _compute_tok_per_s(batch_out: Mapping[str, Any]) -> float:
    """Read ``tokens_per_second`` or derive from ``num_tokens / step_time_seconds``."""
    tok_s = float(batch_out.get("tokens_per_second", 0.0))
    if tok_s > 0.0:
        return tok_s
    step_s = float(batch_out.get("step_time_seconds", 0.0))
    if "num_tokens" in batch_out and step_s > 0.0:
        return float(batch_out["num_tokens"]) / max(step_s, 1e-9)
    return 0.0
```

Inside `_measure_group` and `_record_warnings`, up to 4 zero/missing-gradient fully qualified names (**FQNs**) are appended right onto the warning (`sample=['prelude...']`) so any future dead stage is named immediately.

### Fix 5 — The Auto-Resume Trap Caught by Our New `lr` Diagnostic

On the first restart after merging PR #122, our new `lr=` printout immediately caught a subtle **Hugging Face (HF)** resume pitfall:

```text
[FP8 Debug step=21/40] loss=13.3463 z=6.39e-03 lr=1.58e-04/1.58e-04 gnorm=155.515 ... elr_w=0.322
```

Because `auto_resume_from_hf: true` pulled the old `34.8 GB` step-20 checkpoint back down from HF, PyTorch's `optimizer.load_state_dict()` replaced `param_groups` wholesale — wiping out the new `lr_scale` key and keeping the broken `1:1` LR (`1.58e-04 / 1.58e-04`). Deleting both the remote HF folder and local folder forced a true step-0 restart:

```bash
.venv/bin/python -c '
from huggingface_hub import HfApi
HfApi().delete_folder(
    path_in_repo="helion_7b_dense_looped_k1_8_fp8_rtx6000",
    repo_id="basaanithanaveenkumar/helion",
    repo_type="model",
    commit_message="Remove diverged pre-PR#122 checkpoint before fresh restart",
)
'
rm -rf outputs/runs/pretrain/helion_7b_dense_looped_k1_8_fp8_rtx6000
git pull origin main
./scripts/fp8_7B_looped.sh
```

---

## Live Before vs After (RTX PRO 6000 Blackwell, SM120, `seq_len = 8,192`)

| Metric | Before PR #122 (steps 1–8) | Resumed Pre-Fix Ckpt (steps 21–40) | After PR #122 Fresh (steps 7–20) |
| --- | :---: | :---: | :---: |
| Active `lr` (Muon / AdamW) | `0.015 / 0.015` (1:1, 0 warmup) | `1.58e-4 / 1.58e-4` → `3.00e-4 / 3.00e-4` (1:1) | **`5.25e-5 / 1.05e-6` → `1.50e-4 / 3.00e-6` (50:1)** |
| `loss` | `11.23 → 55.68 → 29.39` | `13.35 → 10.09` (still ticking toward blowup) | **`11.2872 → 11.0575`** (below `ln(65536) = 11.09`) |
| `z_loss` (`coeff = 1e-5`) | `1.27e-3 → 1.87e-2` | `6.39e-3 → 3.74e-3` | **`1.27e-3` flat** (exact baseline) |
| `gnorm` (pre-clip L2) | `14.65 → 260.30` | `155.5 → 22.1` | **`10.4–15.9`** (normal random-init 7B) |
| `zero_g` (dead FP8 layers) | **`0.00 → 0.248 → 0.752`** | `0.00` | **`0.00`** (all 266 FP8 layers active) |
| `fp8_w` / `fp8_g` | `0.019 → 0.026` / `0.001–0.016` | `0.042` / `0.052–0.146` | **`0.018` / `0.002–0.003`** |
| `elr_w` / `elr_g` | `0.111 → 0.206` (+0.015/step) | `0.322 → 0.325` (damaged) | **`0.115` flat / `0.000`** |
| `tok/s` / VRAM | `0` (bug) / `57.7 / 85.9 GiB` | `2,976` / `57.7 / 85.9 GiB` | **`2,972` / `57.7 / 85.9 GiB`** |

---

## Honest Limits & What Is Still Open

- **Verified cleanly through step 20 (1% of peak LR):** Full warmup completion (step `2,000`) and long plateau stability are still running on the RTX PRO 6000; any mid-run spike should be checked directly in `train.log` / TensorBoard.
- **Expected `grad_norm > 10x clip` warnings on steps 1–20:** A freshly initialized `6.785B` / 56-layer model with `vocab = 65,536` naturally produces pre-clip global L2 norms around `10–16` before `embed` and `lm_head` move off random init; `grad_clip_norm: 1.0` handles this cleanly.
- **Pre-PR #122 checkpoints are incompatible:** Resuming a checkpoint written before PR #122 restores the old `1:1` `param_groups` dict without `lr_scale`, so diverged runs must be deleted and restarted from step 0.
- **`weight_norm` refresh cadence:** `StepRunner` recomputes total `weight_norm` on step 1 and every 250 steps, so immediately after a mid-run resume `g/w` briefly divides by the default `1.0` until the next 250-step tick (visible in the resumed `g/w = 1.56e+02` row above).
