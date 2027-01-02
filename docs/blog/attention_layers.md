# Efficient Attention in Helion: GQA, MLA, and Sliding Window Attention

## Why
In a Transformer language model, every new token looks back at previous tokens by reading their **Key–Value (KV) cache**—stored vectors summarizing what came before. With standard **Multi-Head Attention (MHA)**, every query head stores its own key and value vector. On long sequences, that KV cache grows quickly and becomes the main memory bottleneck.

## What
We added four registered PyTorch attention layers to `helion.nn.layers.attention`:

- **Rotary Positional Embedding (RoPE)** (`rotary_embedding`)
- **Grouped-Query Attention (GQA)** (`grouped_query_attention`)
- **Multi-Head Latent Attention (MLA)** (`multi_head_latent_attention`)
- **Sliding Window Attention (SWA)** (`sliding_window_attention`)

Measured on CPU (`B=2, T=128, D=256, H=8`, PyTorch 2.16.0+cpu, averaged over 30 forward passes):

| Layer | Parameters | KV Elements / Token | CPU Forward Latency |
| --- | ---: | ---: | ---: |
| MHA (`num_kv_heads=8`) | 262,144 | 512 | 1.74 ms |
| GQA (`num_kv_heads=2`) | 163,840 | 128 | 1.43 ms |
| MLA (`kv_lora_rank=64, q_lora_rank=96`) | 161,952 | 72 | 2.11 ms |
| SWA (`num_kv_heads=2, window_size=16`) | 163,840 | 128 | 1.58 ms |

Against the MHA baseline, **GQA cuts KV state by 4×** (512 → 128) and runs faster on CPU (1.74 ms → 1.43 ms). **MLA cuts KV state by 7.1×** (512 → 72) with slightly higher dense CPU latency (2.11 ms) because it up-projects the compressed latent tensor on every forward pass.

![Helion Attention & KV-Cache Compression Showcase](assets/helion_impact_attention_kv.mp4)
*Silent 30s showcase (1920×1080 @ 60fps): 2.0s kinetic intro + 26.0s impact (`GQA 4.0×`, `MLA 7.1×` smaller KV cache, palindrome `15+30+15 G/W/L`, fused QKV `434 → 266` GEMMs).*

![Helion Attention KV-Cache Bar Comparison](assets/helion_impact_attention_kv_bars.gif)
*Looping standalone bar comparison (1280×720 @ 30fps, white-and-crimson editorial standard).*

## Ideas from Scratch

### 1. Grouped-Query Attention (GQA)
In **MHA**, if you have 8 query heads, you also compute 8 key heads and 8 value heads. In **Multi-Query Attention (MQA)**, all 8 query heads share just 1 key/value head. **GQA** sits in between: divide the 8 query heads into groups (for example, 2 groups of 4), and let each group share one key/value head.

```mermaid
flowchart LR
    T["Input tokens (B, T, D)"] --> Q["Query heads (8 heads)"]
    T --> K["Key heads (2 heads)"]
    T --> V["Value heads (2 heads)"]
    K --> R["Repeat 4x per group"]
    V --> R
    Q --> A["Scaled Dot-Product Attention"]
    R --> A
    A --> O["Output (B, T, D)"]
```
*Notice:* Only 2 key/value heads are projected and stored; repeating happens just before the attention score multiply.

### 2. Multi-Head Latent Attention (MLA)
Instead of storing full key and value vectors for every head, **MLA** compresses each token into one small shared vector called `kv_latent` (here 64 numbers), normalizes it with **Root Mean Square Normalization (RMSNorm)**, and reconstructs the head-specific keys and values on the fly. Position information uses a **decoupled RoPE** key (`qk_rope_head_dim=8`) that is rotated once and shared across all heads.

```mermaid
flowchart LR
    T["Input tokens (B, T, D)"] --> D["KV Down-Proj"]
    D --> L["kv_latent (64) + RMSNorm"]
    D --> KR["k_rope (8) + RoPE"]
    L --> U["KV Up-Proj -> k_nope, value"]
    U --> C["Concat [k_nope, k_rope]"]
    KR --> C
    C --> A["Scaled Dot-Product Attention"]
```
*Notice:* Caching `kv_latent` (64) + `k_rope` (8) needs only **72 elements per token**, compared to 512 for MHA.

### 3. Sliding Window Attention (SWA)
Full causal attention lets token `i` look at every previous token `0..i`. **SWA** restricts token `i` to the most recent `window_size` tokens (`i - window_size + 1 <= j <= i` when causal, or `|i - j| < window_size` when non-causal). In Helion, SWA also supports grouped-query heads and matches GQA numerically when `window_size >= T`.

## Limitations & Open Work
- These layers use dense PyTorch matrix multiplication and explicit masks rather than custom CUDA, Triton, or FlashAttention kernels.
- On short CPU sequences, SWA still builds a full `(T, T)` mask, so latency (1.58 ms) is close to GQA (1.43 ms) rather than sub-quadratic.
- Incremental KV-cache decoding (`inference/`) is out of scope for this release.
