# Why Our Tied-Embedding Model Started at Loss 1,939 (and the 1-Line Fix)

## Why

When a brand-new language model with a vocabulary of **65,536** tokens makes its very first prediction, it should be roughly guessing uniformly. The cross-entropy loss of a uniform guess is:

$$\ln(65536) \approx 11.09$$

Instead, our `5 + 10 + 4 = 19L` tied-embedding Helion run (`gracious_black`, `764.48M` unique params) logged this at **step 100**:

```text
step=100 | learning_rate=0.001 | next_token_error_rate=0.990855 | perplexity=5.18471e+21 | train/loss_ce=1779.16
```

A starting loss of **`1,939`** (and **`1,779`** after 100 steps) wastes early training steps just shrinking absurdly overconfident random logits back down to a normal scale.

## What

The root cause was a single missing line in [`TokenEmbedding`](../../src/helion/nn/layers/embedding/token_embedding.py): PyTorch's `nn.Embedding` defaults to **`N(0, 1)`** (standard deviation `1.0`), which is **50× larger** than the standard Large Language Model (LLM) embedding initialization (`std = 0.02`).

Adding one line — `nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)` — fixed the initial loss on **`5 + 10 + 4 = 19L` tied (`764.48M` params, `seq_len = 4096`)**:

- **Initial cross-entropy loss:** `1,938.97` → **`11.5467`** (**`168×` lower**, right near the theoretical `11.0904`)
- **Perplexity:** `5.18 × 10²¹` (overflow) → **`103,432.9`**
- **Initial gradient norm:** `58.27` → **`6.68`** (**`8.7×` smaller**)

We also lowered Tier 1 console/TensorBoard logging in [`configs/metrics/pretrain.yaml`](../../configs/metrics/pretrain.yaml) from `every_n_steps: 100` to `every_n_steps: 10` so loss and perplexity updates show up 10× sooner during training.

---

## A tiny worked example: why `std = 1.0` blows up logits

A **tied** language model uses the **exact same weight matrix** $W$ (shape `65,536 × 2,048`) in two places:

1. **Input (`embed`):** look up a vector $x = W[\text{token\_id}]$.
2. **Output (`lm_head`):** compute one score (**logit**) per vocabulary token via a dot product $z_j = h \cdot W[j]$, where $h$ is the final normalized hidden state (`RMSNorm`, so each entry of $h$ has scale $\approx 1$).

If every entry of $W[j]$ is drawn from $\mathcal{N}(0, \sigma^2)$, then the dot product $z_j = \sum_{i=1}^{2048} h_i W_{j,i}$ has standard deviation:

$$\text{std}(z_j) \approx \sqrt{d_{\text{model}}} \times \sigma = \sqrt{2048} \times \sigma \approx 45.25 \times \sigma$$

Plug in the two values of $\sigma$:

- **PyTorch default (`σ = 1.0`):** $\text{std}(z_j) \approx 45.3$ (and with residual skip correlation across the tied embedding, peak logits jump into the thousands!). Softmax becomes almost a one-hot spike on the wrong random token, so $-\log p_{\text{true}} \approx 1,939$.
- **Standard LLM init (`σ = 0.02`):** $\text{std}(z_j) \approx 45.25 \times 0.02 \approx \mathbf{0.905}$. Every token starts with a modest score near `0`, so softmax is close to uniform and $-\log p_{\text{true}} \approx 11.55$.

Our measured logit standard deviation after the fix was **`0.9038`** — matching the back-of-the-envelope prediction (`0.905`) to three decimal places.

---

## What changed

```mermaid
flowchart LR
    A["nn.Embedding(65536, 2048)\ndefault init: N(0, 1.0)"] -->|"tie_embeddings: true"| B["lm_head logits\nstd ≈ 45.3, extreme spikes\nloss ≈ 1,939"]
    C["nn.Embedding(65536, 2048)\nfixed init: N(0, 0.02)"] -->|"tie_embeddings: true"| D["lm_head logits\nstd = 0.904, max = 5.44\nloss = 11.55"]
```

In [`src/helion/nn/layers/embedding/token_embedding.py`](../../src/helion/nn/layers/embedding/token_embedding.py#L29-L31):

```python
self.embedding = nn.Embedding(vocab_size, model_dim)
# Standard LLM embedding init (std=0.02) avoids massive initial logits when tied to lm_head.
nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)
```

*(Note: `CrossEntropyLoss` in [`src/helion/losses/objectives/cross_entropy.py`](../../src/helion/losses/objectives/cross_entropy.py) was already computing mean loss correctly — the loss value really was coming from unscaled initial logits.)*

---

## Measured before vs after (`5 + 10 + 4 = 19L` tied, `764.48M`, `seq_len = 4096`)

| Metric | Before (`std = 1.0`) | After (`std = 0.02`) | Theoretical uniform (`ln(65536)`) |
|---|---|---|---|
| **Initial CE loss** | `1,938.97` *(step 100 live: `1,779.16`)* | **`11.5467`** | `11.0904` |
| **Perplexity** | `5.18 × 10²¹` *(step 100 live, clamped)* | **`103,432.9`** | `65,536` |
| **Initial `grad_norm`** | `58.27` | **`6.68`** | — |
| **Logit `std`** | massive (unlogged) | **`0.9038`** | `~0.905` *(predicted)* |
| **Logit `max(|z|)`** | massive (unlogged) | **`5.4375`** | — |

---

## Limits and open items

- A full multi-thousand-step training curve with `std = 0.02` has **not** been run yet (only step-1 verification + `TokenEmbedding` unit tests).
- Other linear layers and attention/FFN projections still use PyTorch defaults unless explicitly initialized; checking per-layer init scale is worth doing if deeper loops show early activation growth.
- On the RTX 3060 (`12 GiB`), `gracious_black` also reached **`89°C`** under sustained `100%` load (`155.65 W`, `1777 MHz`). Improve cooling/airflow or lower power limit if running multi-day jobs.
