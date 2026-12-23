# Attention Layers Specification

## 1. What is it?
A minimal `helion` core registry/config scaffold plus four registered PyTorch attention layers in
`src/helion/nn/layers/attention/`:

- `RotaryEmbedding` (`"rotary_embedding"`)
- `GroupedQueryAttention` (`"grouped_query_attention"`)
- `MultiHeadLatentAttention` (`"multi_head_latent_attention"`)
- `SlidingWindowAttention` (`"sliding_window_attention"`)

## 2. Who is it for?
Downstream Helion LLM/VLM transformer blocks (`nn/blocks/`) and ML engineers configuring
attention layers from standalone YAML files via the `LAYERS` registry.

## 3. What is it not?
Out of scope for this task:

- Full transformer blocks or models (`nn/blocks/`, `nn/models/`).
- KV-cache / incremental autoregressive decoding (`inference/`).
- Custom CUDA, Triton, or FlashAttention kernels.
- Section 9 recipe migration (`configs/recipes/` with `base:`/`overrides:`).

## 4. What does done look like?
- Package installs cleanly with `uv` in `.venv` (`torch`, `pydantic`, `pyyaml`, `loguru`).
- Standalone YAML configs under `configs/layers/` load and build each layer via `LAYERS`.
- Independent visible tests (`tests/core/`, `tests/nn/layers/attention/`) and held-out behaviour
  tests (`tests/_held_out/`) pass with `pytest`.
- `ruff check src tests` and `mypy src` pass with zero errors.
- Beginner-friendly blog post exists at `docs/blog/attention_layers.md` with measured numbers.
- `README.md` documents the folder tree, data flow, and how to add a registered component.
- Independent review agent signs off with zero `blocker` or `major` findings.

## 5. Features & Exact Contracts

### Core Registry & Config Errors
All custom errors inherit from `NodeError`:
- `NodeError(Exception)`
- `DuplicateNameError(NodeError)` — registering a name that already exists.
- `UnknownTypeError(NodeError)` — building or looking up an unregistered name.
- `ConfigSchemaError(NodeError)` — invalid YAML, duplicate YAML keys, missing `type`, or invalid fields.

`StrictModel(BaseModel)` configures `extra="forbid"` so unknown config keys raise validation errors.
`Registry(name)` supports `@reg.register(name)`, `reg.get(name)`, `reg.build(config)`, `name in reg`,
and `reg.names()`. The global layer registry is `helion.core.registry.LAYERS`.
`load_layer_from_yaml(path)` parses YAML with duplicate-key detection and builds via `LAYERS`.

### Shared Attention Conventions (`AttentionBase`)
- Registered layers: `grouped_query_attention`, `multi_head_latent_attention`,
  `sliding_window_attention`, and `rotary_embedding`.
- Input `tokens`: floating tensor of shape `(B, T, D)` where `D == model_dim`.
  Raise `ValueError` if `tokens.ndim != 3` or `tokens.shape[-1] != model_dim`.
- Optional `attention_mask`:
  - Boolean (`True` = attend, `False` = mask out): shapes `(B, T)`, `(T, T)`, `(B, 1, 1, T)`,
    `(B, 1, T, T)`, or `(B, H, T, T)`.
  - Additive floating mask: shapes `(T, T)`, `(1, 1, T, T)`, `(B, 1, T, T)`, or `(B, H, T, T)`.
  - Raise `ValueError` on invalid rank or shape mismatch.
- Causal masking (`is_causal: bool = True`): query position `i` attends only to `j <= i`.
- Attention probabilities:
  - Scores scaled by `1 / sqrt(head_dim)` (for MLA, `1 / sqrt(qk_nope_head_dim + qk_rope_head_dim)`).
  - Masked positions set to `-inf` before softmax.
  - Softmax computed in `float32` and cast back to `query.dtype`.
  - Fully masked rows yield `0.0` via `torch.nan_to_num(weights, nan=0.0)`.
  - `weights` in the returned dict is post-softmax probabilities `(B, H, T, T)` (before dropout).
  - Dropout is applied to `weights` before multiplying by `value`.
- Return type: `dict[str, Tensor]` with at least `"output"` `(B, T, model_dim)`,
  `"weights"` `(B, H, T, T)`, `"query"`, `"key"`, `"value"` (and `"kv_latent"` for MLA).

### `RotaryEmbedding` (`"rotary_embedding"`)
- Args: `head_dim: int` (positive even), `max_seq_len: int = 2048` (`>= 1`), `base: float = 10000.0` (`> 0`).
- `forward(tokens: Tensor, position_offset: int = 0) -> Tensor`:
  - Input shape `(B, H, T, head_dim)`; raise `ValueError` on invalid rank, `head_dim` mismatch, or negative `position_offset`.
  - Uses standard half-split RoPE: split last dim into `x1, x2` of size `head_dim // 2`, return
    `cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)`.
  - Dynamically extends cached `cos`/`sin` buffers if `position_offset + T > max_seq_len`.
  - Preserves L2 norm along the last dimension.

### `GroupedQueryAttention` (`"grouped_query_attention"`)
- Args: `model_dim`, `num_heads`, `num_kv_heads`, `dropout: float = 0.0`,
  `is_causal: bool = True`, `use_bias: bool = False`.
- Validates `model_dim > 0`, `num_heads > 0`, `num_kv_heads > 0`, `model_dim % num_heads == 0`,
  `num_heads % num_kv_heads == 0`, and `0.0 <= dropout < 1.0`.
- Repeats K/V heads by `num_heads // num_kv_heads`.
- Matches multi-head attention (MHA) when `num_kv_heads == num_heads` and multi-query attention
  (MQA) when `num_kv_heads == 1`.

### `MultiHeadLatentAttention` (`"multi_head_latent_attention"`)
- DeepSeek-V2/V3 style low-rank KV compression with decoupled RoPE.
- Args: `model_dim`, `num_heads`, `kv_lora_rank`, `qk_nope_head_dim`, `qk_rope_head_dim`
  (positive even), `v_head_dim`, `q_lora_rank: int | None = None`, `dropout: float = 0.0`,
  `is_causal: bool = True`, `use_bias: bool = False`, `max_seq_len: int = 2048`,
  `rope_base: float = 10000.0`.
- KV path: down-project `model_dim -> kv_lora_rank + qk_rope_head_dim`, split into `kv_latent`
  and shared `k_rope`; normalize `kv_latent` with `nn.RMSNorm(kv_lora_rank)`; up-project
  `kv_latent -> num_heads * (qk_nope_head_dim + v_head_dim)`; apply `RotaryEmbedding` to
  `k_rope` and expand across `num_heads`; concatenate `[k_nope, k_rope]` for `key`.
- Q path: if `q_lora_rank is None`, direct `model_dim -> num_heads * (qk_nope_head_dim + qk_rope_head_dim)`;
  otherwise `model_dim -> q_lora_rank` -> `nn.RMSNorm(q_lora_rank)` ->
  `num_heads * (qk_nope_head_dim + qk_rope_head_dim)`. Apply `RotaryEmbedding` to `q_rope` and
  concatenate `[q_nope, q_rope]` for `query`.
- Returns `{"output", "weights", "kv_latent", "query", "key", "value"}`.

### `SlidingWindowAttention` (`"sliding_window_attention"`)
- GQA-capable attention restricted to a local window of size `window_size >= 1`.
- Args: `model_dim`, `num_heads`, `num_kv_heads`, `window_size`, `dropout: float = 0.0`,
  `is_causal: bool = True`, `use_bias: bool = False`.
- When `is_causal=True`, query `i` attends to `j` with `i - window_size + 1 <= j <= i`.
- When `is_causal=False`, query `i` attends to `j` with `|i - j| < window_size`.
- Matches `GroupedQueryAttention` numerically when `window_size >= T` with identical weights.
