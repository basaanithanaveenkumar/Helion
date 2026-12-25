# Fill-in-the-Middle (FIM) Code Formatting in Helion

## Why

Standard Large Language Model (LLM) pretraining predicts the next token strictly from left to right. That works well for prose, where you usually write from the start of a paragraph to the end. It breaks down for code editing: developers frequently put their cursor inside an existing function and ask a model to write the missing lines while both the code above (**prefix**) and the code below (**suffix**) are already on screen.

If the model only ever saw left-to-right text during pretraining, it cannot use the suffix when predicting the missing middle.

## What

Helion adds a registered data processor, **`FimFormatter`** (`@PROCESSORS.register("fim_formatter")`), in [`src/helion/data/preprocessing/fim_formatter.py`](../../src/helion/data/preprocessing/fim_formatter.py) with mirrored unit tests in [`tests/data/preprocessing/test_fim_formatter.py`](../../tests/data/preprocessing/test_fim_formatter.py).

- Reorders eligible **code** documents into **Prefix-Suffix-Middle (PSM)** or **Suffix-Prefix-Middle (SPM)** order following Bavarian et al. (2022).
- Uses three sentinel tokens already reserved in Helion's tokenizer layout: `<|fim_prefix|>`, `<|fim_suffix|>`, and `<|fim_middle|>`.
- Leaves non-code documents (`domain != "code"`) and short snippets (`len(text) < 3`) untouched.
- Deterministic via an explicit `seed` (`random.Random(seed)`).
- No extra loss function is added: the model learns infilling through standard next-token Cross-Entropy (CE) on the reordered sequence.

## A tiny worked example

Take a short Python function:

```python
def add(a, b):
    return a + b
```

Pick two distinct cut points so the document splits into three non-empty pieces:

- `prefix`: `"def add(a, b):\n    "`
- `middle`: `"return "`
- `suffix`: `"a + b"`

Now we rearrange those pieces so the missing `middle` sits at the **end**, where a normal left-to-right model can predict it while attending to both `prefix` and `suffix`:

- **PSM (Prefix-Suffix-Middle):**
  ```text
  <|fim_prefix|>def add(a, b):
      <|fim_suffix|>a + b<|fim_middle|>return 
  ```
- **SPM (Suffix-Prefix-Middle):**
  ```text
  <|fim_prefix|><|fim_suffix|>a + b<|fim_middle|>def add(a, b):
      return 
  ```

Notice the subtle difference in SPM: `<|fim_prefix|>` and `<|fim_suffix|>` sit right next to each other before the suffix, so the model sees the suffix first and then the prefix right before the middle. That makes the boundary between the end of `prefix` and the start of `middle` seamless for the model.

## How it flows in Helion

```mermaid
flowchart LR
    Doc["Raw document + domain"] --> Check{"domain == 'code'\nand len(text) >= 3?"}
    Check -->|No| Keep["Return text unchanged"]
    Check -->|Yes| Roll{"RNG < fim_rate?"}
    Roll -->|No| Keep
    Roll -->|Yes| Split["Sample 2 cut points\n0 < i < j < len(text)"]
    Split --> Mode{"RNG < spm_rate?"}
    Mode -->|Yes| SPM["PSM off -> SPM:\n<prefix><suffix>suffix<middle>prefix+middle"]
    Mode -->|No| PSM["PSM:\n<prefix>prefix<suffix>suffix<middle>middle"]
```

## Defaults and parameters

| Parameter | Default | Meaning |
|---|---|---|
| `fim_rate` | `0.5` | Probability of transforming an eligible code document into FIM order |
| `spm_rate` | `0.5` | Given a document is transformed, probability of choosing SPM over PSM |
| `prefix_token` | `"<|fim_prefix|>"` | Sentinel marking the prefix section |
| `middle_token` | `"<|fim_middle|>"` | Sentinel marking the middle target section |
| `suffix_token` | `"<|fim_suffix|>"` | Sentinel marking the suffix section |
| `seed` | `42` | Seed for the isolated `random.Random` instance |

## Honest limits

- `FimFormatter` operates at the **character level** (`len(text) >= 3`, sampling indices in `range(1, len(text))`). A cut can fall inside a word or multi-byte identifier, which teaches robustness but differs from token-level or line-level FIM.
- It is a **data format processor**, not yet wired automatically into every offline packing cache on disk. Existing `data/cache/tokens/` caches are untouched until explicitly rebuilt with the processor enabled.
- No downstream code-infilling benchmark (for example HumanEval-Infilling) has been measured yet; the processor is verified by unit tests only.
