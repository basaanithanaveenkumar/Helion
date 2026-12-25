# Soft Orthogonality Regularization in Helion

## Why

In a neural network layer, a weight matrix $W$ maps inputs to outputs using its rows (or columns) as learned directions. If many rows point in nearly the same direction, the layer wastes capacity computing redundant features and becomes more sensitive to small input noise.

**Orthogonality regularization** gently nudges those directions to stay perpendicular to each other and close to unit length. It is optional and rarer than standard weight decay or z-loss, so it stays off by default.

## What

Helion adds a registered regularizer, **`OrthogonalityLoss`** (`@LOSSES.register("orthogonality_loss")`), in [`src/helion/losses/regularizers/orthogonality_loss.py`](../../src/helion/losses/regularizers/orthogonality_loss.py) with mirrored unit tests in [`tests/losses/regularizers/test_orthogonality_loss.py`](../../tests/losses/regularizers/test_orthogonality_loss.py).

- Computes the soft penalty $\text{coeff} \times \text{mean}\!\left((G - I)^2\right)$ in **`float32`**.
- Picks the **smaller Gram matrix** automatically: $W W^\top$ when rows $\le$ cols, or $W^\top W$ when cols $<$ rows, avoiding unnecessary quadratic memory.
- Defaults to `coeff = 0.0` (disabled) and short-circuits to a zero `float32` scalar when `coeff == 0.0` or `weight.numel() == 0`.
- Rejects non-2D tensors and negative or `NaN` coefficients with a clear `ValueError`.

## A tiny worked example

Suppose $W$ is a $2 \times 2$ weight matrix with two identical rows:

$$
W = \begin{bmatrix} 1 & 0 \\ 1 & 0 \end{bmatrix}
$$

Its Gram matrix measures the dot product of every pair of rows:

$$
G = W W^\top = \begin{bmatrix} 1 & 1 \\ 1 & 1 \end{bmatrix}
$$

We want $G$ to look like the identity matrix $I = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}$ (length $1$ on the diagonal, dot product $0$ off the diagonal):

$$
G - I = \begin{bmatrix} 0 & 1 \\ 1 & 0 \end{bmatrix}, \qquad
\text{mean}\!\left((G - I)^2\right) = \frac{0 + 1 + 1 + 0}{4} = 0.5
$$

If instead $W$ is orthogonal (say $W = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}$ or a rotation matrix), then $G = I$ and the penalty is **exactly `0.0`**.

## Why pick the smaller Gram matrix?

For a rectangular weight matrix of shape `(R, C)`:

```mermaid
flowchart LR
    W["Weight matrix W (R x C)"] --> Cast["Cast to float32"]
    Cast --> Cmp{"R <= C?"}
    Cmp -->|Yes| RowG["G = W @ W.T  (R x R)"]
    Cmp -->|No| ColG["G = W.T @ W  (C x C)"]
    RowG --> Pen["penalty = mean((G - I)^2)"]
    ColG --> Pen
    Pen --> Scale["loss = coeff * penalty"]
```

A projection with shape `(256, 4096)` has a `(256, 256)` row Gram matrix (`262 KB` in `float32`) versus a `(4096, 4096)` column Gram matrix (`67 MB` in `float32`) — **256× smaller**.

## Honest limits

- `OrthogonalityLoss` is **disabled by default (`coeff = 0.0`)** and is not added to `configs/losses/pretrain.yaml` because most modern Large Language Models (LLMs) and Mixture-of-Experts (MoE) models train well without it, and Muon already orthogonalizes 2D updates.
- Large-scale pretraining ablations comparing `coeff > 0` against `coeff = 0` have not been run in Helion yet.
- It enforces soft orthogonality on individual 2D weight tensors; it does not enforce cross-expert orthogonality between separate expert matrices.
