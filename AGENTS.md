# AGENTS.md

Behavioral guidelines to reduce common LLM coding mistakes. Merge with project-specific instructions as needed.

**Tradeoff:** These guidelines bias toward caution over speed. For trivial tasks, use judgment.

## 1. Think Before Coding

**Don't assume. Don't hide confusion. Surface tradeoffs.**

Before implementing:
- State your assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them - don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.
- **Ask questions one by one — never group multiple questions into a single message.**

## 2. Simplicity First

**Minimum code that solves the problem. Nothing speculative.**

- No features beyond what was asked.
- No abstractions for single-use code.
- No "flexibility" or "configurability" that wasn't requested.
- No error handling for impossible scenarios.
- If you write 200 lines and it could be 50, rewrite it.

Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

## 3. Surgical Changes

**Touch only what you must. Clean up only your own mess.**

When editing existing code:
- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it - don't delete it.

When your changes create orphans:
- Remove imports/variables/functions that YOUR changes made unused.
- Don't remove pre-existing dead code unless asked.

The test: Every changed line should trace directly to the user's request.

## 4. Goal-Driven Execution

**Define success criteria. Loop until verified.**

Transform tasks into verifiable goals:
- "Add validation" → "Write tests for invalid inputs, then make them pass"
- "Fix the bug" → "Write a test that reproduces it, then make it pass"
- "Refactor X" → "Ensure tests pass before and after"

For multi-step tasks, state a brief plan:
```
1. [Step] → verify: [check]
2. [Step] → verify: [check]
3. [Step] → verify: [check]
```

Strong success criteria let you loop independently. Weak criteria ("make it work") require constant clarification.

---

**These guidelines are working if:** fewer unnecessary changes in diffs, fewer rewrites due to overcomplication, and clarifying questions come before implementation rather than after mistakes.

## 5. Engineering Spec

**Apply to all code you write, in addition to the guidelines above.**

1. **Production code:** handle real failures, no demo shortcuts.
2. **SOLID and OOP:** small classes with one job, depend on abstractions.
3. **Modular, packagable code:** importable package, no script-style logic in modules.
4. **One class per file.**
5. **Naming:** clear, conventional names (PEP 8 for Python).
6. **Documentation:** proper docs, with Mermaid diagrams where they help.
7. **Docstrings and comments:** docstrings on public code, comments that explain the why.
8. **Tests:** unit tests and integration tests.
9. **Logging and exceptions:** Use loguru, not print or `logging`. Save training logs to `<ckpt_dir>/train.log` (or `<output_root>/<recipe_name>/<stage>/train.log` once section 9 recipes exist; section 9.7 logging rules apply from section 1 onwards). Raise specific exceptions with useful messages.
10. **Efficiency:** use the right data structures and algorithms where it matters.
11. **Repo structure:** follow a standard production layout (`src/`, `tests/`, `configs/`, `docs/`).
12. **Design patterns:** use them where they fit, not for show.
13. **Configs:** YAML or JSON files with a config loader (standalone self-contained `StrictModel` configs under `configs/` during sections 1–8, and base/override recipes in section 9 once enabled).
14. **Registries:** MMDetection-style registries. Register every layer, block, model, loss, metric, dataset, loader, preprocessor, generator, visualizer, optimizer and schedule.
15. **Licenses:** pick commercial-friendly permissive libraries only (`MIT`, `Apache-2.0`, `BSD-2-Clause`, `BSD-3-Clause`, `PSF-2.0`, `ISC`).
16. **Readable code, no AI slop:** a human can follow it, with comments that explain the steps one by one.

When this spec conflicts with Simplicity First, keep the logic simple and keep the structure rules (one class per file, registries, tests).

## Helion project rules

- Project/CLI suite is **Helion** (`helion-*`), Python package name is `helion` (`src/helion/`, imports `from helion...`, CLI entry points `helion-*` / `python -m helion.cli.run`).
- Scope: frontier ML models with an **LLM** at the base, cleanly extensible to **VLM** (vision encoders, multimodal projectors/connectors, image/video processors, multimodal datasets, and VLM model families) without introducing vision-only dependencies into base LLM modules.
- Push to `main` only when the user explicitly asks.
- Code style: one class per file, SOLID, docstrings, step-by-step `forward` with a shape comment on every tensor line, and one understandable operation per line with concise inline comments:
  ```python
  g = self.gate(x)      # linear
  g = F.silu(g)         # activation: g * sigmoid(g)
  u = self.up(x)        # linear, no activation
  h = g * u             # gating: element-wise multiply
  return self.down(h)   # linear
  ```
- Metrics: every metric must be registered in `METRICS` and selected in the YAML config, explicitly choosing which metrics are logged (console / `train.log`) and which are logged to TensorBoard.
- Layers: `nn/layers` never imports `nn/blocks` or `nn/models`; `nn/blocks` never imports `nn/models`; `nn`, `losses`, and `metrics` never import `training`, `evaluation`, `inference`, `rl`, `cloud`, or `cli`; if online RL post-training (e.g., RLVR/GRPO) is added, `rl` contains only RL algorithms/policies/rewards/pipelines.
- Use loguru for logging (single-site exception handling at CLI entry points via `ExceptionHandler`), validated YAML configs (`configs/` — Section 9 node graphs & recipes under `configs/recipes/` with `base:`/`overrides:`), registries for every component listed in item 14 plus `LAUNCHERS`, and permissive commercial-use libraries only (`MIT`, `Apache-2.0`, `BSD`, `PSF-2.0`, `ISC`).
- Project skills and workflow notes live under `.agents/skills/helion-dev/SKILL.md` (symlinked at `.claude/skills/helion-dev/SKILL.md`).

## Spec-Driven Development

**Write the spec before the code. If the spec has a hole, ask. Don't guess.**

Before building anything non-trivial (a feature, module, notebook, pipeline or refactor), check that the request answers all five questions:

1. **What is it?** The thing being built, in one or two sentences.
2. **Who is it for?** The user or system that will use it.
3. **What is it not?** The non-goals and out-of-scope items.
4. **What does done look like?** Observable, checkable criteria (tests that pass, outputs produced, numbers reached).
5. **What feature do I want in this?** The specific capabilities it must have.

Rules:
- If any answer is missing or vague, stop and ask **one question at a time** (wait for the user's answer before asking the next). Don't ask about the ones already answered, and don't bundle questions in a group.
- Once all five are known, write them as a short spec (in the reply, or in `docs/` for larger work) and get a go-ahead before implementing.
- Turn "what does done look like" into the success criteria for Goal-Driven Execution: write the tests or checks first, then build until they pass.
- Anything in "what is it not" is a hard boundary. If it seems needed, raise it instead of building it.
- Skip this for trivial tasks (a typo, a rename, a one-line fix) and for requests that already state all five.

## Blog post per topic

Every new topic (a feature, a model change, a study or an experiment) gets a blog post, written as part of the work, not afterwards:

- **Where:** on the repository's project page, as a new post in the page's existing theme (same fonts, colours, layout and navigation), linked from the page's index. A repository without a project page gets the post under `docs/blog/`, styled like its nearest sibling project's page.
- **Format:** every post opens with two short sections before any detail: **Why** (the problem, and why it matters, in plain words) and **What** (what was built or changed, and the headline result with its number). The details, figures and limits follow.
- **Reader:** a beginner in deep learning. Build every idea from scratch: a picture or a tiny worked example first, then the definition, then how this project does it. Expand every acronym on first use; no unexplained jargon.
- **Visuals:** clear, attractive figures and short looping animations that make the idea obvious at a glance (diagrams, before/after comparisons, step-by-step builds), each with a caption that says what to notice.
- **Showcase Video per Blog Post (White & Crimson Standard):** follow `.agents/skills/helion-visual-media/SKILL.md` — every new blog post must generate and embed a silent (`-an`, no audio or music), `1920×1080 @ 60fps` (`H.264 High`, `yuv420p`) MP4 in `docs/blog/assets/` (`![caption](assets/<name>.mp4)`), synced and embedded on `project-page/` via `python scripts/build_project_page.py`. Follow the canonical style of `docs/blog/assets/helion_7b_fp8_showcase.mp4`:
  - **Palette & typography:** `#FFFFFF` white canvas, `#F8F9FB` light card containers, `#0F172A` ink, `#475569` slate, `#E2E8F0` hairlines, `#DC2626` crimson accent, `#FEF2F2`/`#FCA5A5` soft red tint; Lato + NotoSansMono typography.
  - **Intro & impact-first pacing:** the opening title intro must be **strictly capped at 2.0 seconds** with crisp kinetic animation (expanding crimson rule, animated dot/ring accent, staggered character/word slide-in reveal for the model title, smooth underline wipe). Devote **≥85% of the runtime** (~26s of a 30s video) directly to measurable impact, and end with a tight 2.0s closing card.
  - **Required flow:** (1) 2.0s kinetic animated model title (plus persistent top-right `● HELION 7B` mark on content slides); (2) paired horizontal bar comparisons per optimizer step (`BF16` slate `#64748B` vs `FP8` / improved crimson `#DC2626`, e.g., `tok/s`, `s/step`, `M tok/day`, `Peak VRAM`, with right-aligned deltas and live single-step race — no Python-hook or host-pipeline clutter); (3) simple, beginner-readable architecture diagram (e.g., Looped Transformer `Prelude → Shared Core × k → Coda` + live effective-layers bar); (4) real measured convergence curve (2× supersampled crimson EMA + faint raw trace); (5) 2.0s closing card.
- **Comparison Bar Images & Looping Bar GIFs (White & Crimson Video Style):** every before/after comparison in `docs/blog/assets/` must ship both:
  - A static `1920×1080` comparison bar image matching the exact white-background + crimson-red paired horizontal bar style of the showcase video (`#FFFFFF` canvas, `#F8F9FB` card containers, `#64748B` slate baseline bar vs `#DC2626` crimson improved bar, right-aligned monospace values and deltas, persistent top-right `● HELION 7B` mark, Lato + NotoSansMono typography — no dark-mode panels, rainbow palettes, or vertical-bar comparison charts).
  - A standalone looping animated bar-comparison GIF (`docs/blog/assets/<name>_bars.gif`, `1280×720 @ 30fps`, ~6.5s loop with ~2.3s final hold, encoded via `ffmpeg` two-pass `palettegen`/`paletteuse`) animating the paired horizontal bars and live single-step race in the exact same color code and style.
- **Honesty:** real measured numbers against a named baseline; say plainly what failed and what is still open. No hype words.
- Link the post from the pull request that introduces the topic.

## Project-Specific Visualization, Caching, Logging & Approval Rules

1. **Approval Gate:** Present the spec/plan and get explicit user approval before implementing non-trivial changes or regenerating visualizations.
2. **Dataset-Native Visualizations:** Epoch/checkpoint visualizations and qualitative probes (e.g., attention maps, training/perplexity/gradient curves, generation rollouts, and for VLM stages: image-text grounding / visual attention overlays) MUST run by default across stages and on the **dataset/modality actually trained on** (e.g., text pretrain corpora during LLM pretrain, instruction/reasoning datasets during midtrain/posttrain, multimodal datasets during VLM stages).
3. **Persist `loguru` Logs:** Save all `loguru` training logs to `<ckpt_dir>/train.log` on every training run (section 9.7 logging applies from section 1 onwards, using `<ckpt_dir>/train.log` until section 9 recipes exist and `<output_root>/<recipe_name>/<stage>/train.log` afterwards).
4. **Reuse Offline Caches:** Reuse existing offline tokenized/packed dataset caches and multimodal/vision feature caches (e.g., `data/cache/tokens`, `data/cache/vision` + checkpoint fallback dirs) and completion manifests across runs; never regenerate or re-stream cached entries.
5. **Config-Driven Metric & TensorBoard Logging:** Every metric must be registered in `METRICS` and selected in config, explicitly specifying which metrics are logged (e.g., console/`train.log`) and which are logged to TensorBoard.

# ML repo rules for the structure
Precedence: Helion project rules, then these ML repo rules, then sections 1–5.
For a requested restructuring task, moving, splitting and renaming code is in scope, and the ML code style and comment rules apply to the code being refactored. The rest of section 3 still applies: don't delete pre-existing dead code or change unrelated behaviour.
A behaviour-preserving refactor does not need a blog post.

Restructure this repository's ML code into a production-quality, modular, registry-driven package. Execute the whole refactor on a new git branch; a plan or partial cleanup is not a completed task. Behaviour and numerical results must not change. Report bugs, don't silently fix them.

# 1. Understand first
- Read the README, agent instructions, configs, tests and all source files.
- Detect the framework, task type, entry points and data flow.
- Write docs/refactor_map.md: every old file and class → its new path.
Include the spec answers, get my approval once, then proceed through all packages.
Ask again before regenerating visualizations or changing compatibility.

# 2. Target structure
Top-level packages, inside `src/helion/`:

- `core/` — registry, builder, config loading, base interfaces
- `nn/layers/` — single operations (e.g. attention, embeddings, normalization)
- `nn/blocks/` — compositions of layers (e.g. encoder, decoder, fusion, heads)
- `nn/models/` — complete networks (e.g. backbones, model families, baselines)
- `losses/objectives/` — main training objectives
- `losses/regularizers/` — penalty terms
- `losses/composite/` — weighted combinations
- `metrics/quality/` — task performance
- `metrics/diagnostics/` — training and representation health
- `metrics/performance/` — latency, throughput, memory
- `data/` — datasets, preprocessing, generation, loaders
- `training/` — trainer, optimizers, schedules, checkpointing
- `evaluation/` — evaluators, probes
- `visualization/` — plots and renderers
- `logging_utils/` — experiment loggers
- `cli/` — thin entry points
- `inference/` — generation, KV-cache, decoding, serving (only if needed)
- `rl/` — algorithms, policies, rewards, pipelines (optional; only if RLVR/GRPO post-training is used)
- `cloud/` — cloud GPU launchers (`gcp/`, `colab/`)
- `hub/` — Hugging Face streaming and publishing helpers

Structure rules:
- `nn/`, `losses/` and `metrics/` contain only the three subfolders shown, plus `__init__.py`.
- Group files into subfolders by family, using names that fit this repo.
- Create only what the repo needs. No empty folders.
- Move files with `git mv`. Leave no old copies or shims.

# 3. Modularity
- One class per file. Split large blocks into named submodules.
- Files under 200 lines, functions under 40.
- Shared logic goes in a base class or shared layer, never copied.
- Use design patterns only where they remove real complexity.
- No circular imports. `nn/`, `losses/` and `metrics/` never import from `training/`.

# 4. Registry
- Register every layer, block, model, loss, metric, dataset, loader, preprocessor, generator, visualizer, optimizer, schedule, and cloud launcher (`LAUNCHERS`).
- Build them from config. Duplicate or unknown names raise clear errors.

# 5. Naming
- **Python modules & packages (PEP 8):** Strictly lowercase `snake_case` (`a-z`, `0-9`, `_`) — no `CamelCase`, hyphens, spaces, or version/numeric suffixes (`*_v2.py`, `*_new.py`, `*_old.py`, `*_2.py`).
- **1-to-1 class-to-module match:** Name every single-class `.py` file the exact `snake_case` of its class (e.g., `GroupedQueryAttention` -> `grouped_query_attention.py`, `RotaryEmbedding` -> `rotary_embedding.py`). Non-class modules use a crisp 1–3 word noun (`registry.py`, `builder.py`, `train.py`).
- **Short, single-concept Python filenames (1–4 words):** Name the single responsibility — never sentence-like, changelog, or conjunction names (`_and_`, `_with_`, `_fixes`, `_patch`, `_temp`).
- **No folder/module stuttering:** Never repeat the package/folder name in the `.py` filename or class path (write `losses/objectives/cross_entropy.py`, not `losses/objectives/objective_cross_entropy_loss.py`; write `rl/config/ppo.py`, not `rl/config/rl_config_ppo_config.py`; avoid `foo/foo.py` unless it is the sole entry module).
- **Never shadow stdlib or third-party modules:** Never name a `.py` file or package `types.py`, `typing.py`, `logging.py`, `io.py`, `math.py`, `random.py`, `json.py`, `copy.py`, `time.py`, `os.py`, `sys.py`, `torch.py`, `numpy.py`, or `config.py` if it conflicts with a sibling package.
- **Banned dumping-ground module names:** Never create `utils.py`, `helpers.py`, `common.py`, `misc.py`, `tools.py`, `shared.py`, `stuff.py`, `fixes.py`, or `tmp*.py` (nor throwaway variables like `x1`, `tmp`, `out2`).
- **1-to-1 mirrored test modules:** `src/helion/<pkg>/<module>.py` -> `tests/<pkg>/test_<module>.py`. Never bundle unrelated tests into `test_*_and_*_fixes.py`.
- **Clean `__init__.py` exports:** `__init__.py` contains only lightweight re-exports and `__all__` (no heavy logic or side-effecting imports).
- **Config files, identifiers & compatibility:** Short lowercase `snake_case` `.yaml` config files (`midtrain.yaml`, `cross_entropy.yaml`); `PascalCase` classes, verb `snake_case` functions, descriptive variables (`input_tokens`, `num_heads`), `is_`/`has_`/`use_` booleans, one term per concept across the repo; rename existing modules only during an approved refactor (Section 8 compatibility rules still apply).

# 6. Code and comments
- Type hints and a short docstring on every public class and function.
- In `forward()`, put a shape comment on every tensor line. Comments elsewhere explain why.
- `forward()` reads as numbered steps, one operation per line.
- Write code step-by-step in an understandable way, with concise inline comments explaining each operation:
  ```python
  g = self.gate(x)      # linear
  g = F.silu(g)         # activation: g * sigmoid(g)
  u = self.up(x)        # linear, no activation
  h = g * u             # gating: element-wise multiply
  return self.down(h)   # linear
  ```
- Expose intermediate values for debugging. Where changing a return type would break callers, keep the existing one.

Example style (do not add to the repo or replace existing code with it):

```python
from helion.core.registry import LAYERS

@LAYERS.register("grouped_query_attention")
class GroupedQueryAttention(nn.Module):
    def forward(self, tokens: Tensor) -> dict[str, Tensor]:
        # Step 1: project tokens and split into heads.
        query = self._split_heads(self.query_projection(tokens), self.num_heads)  # (B, H_q, T, d)
        key = self._split_heads(self.key_projection(tokens), self.num_kv_heads)  # (B, H_kv, T, d)
        value = self._split_heads(self.value_projection(tokens), self.num_kv_heads)  # (B, H_kv, T, d)
        # Step 2: repeat K/V heads, compute scaled dot-product scores, apply softmax.
        group_size = self.num_heads // self.num_kv_heads
        key = key.repeat_interleave(group_size, dim=1)  # (B, H_q, T, d)
        value = value.repeat_interleave(group_size, dim=1)  # (B, H_q, T, d)
        scores = (query @ key.transpose(-2, -1)) / math.sqrt(self.head_dim)  # (B, H_q, T, T)
        weights = scores.softmax(dim=-1)  # (B, H_q, T, T)
        # Step 3: mix values, merge heads, and project out.
        attended = (weights @ value).transpose(1, 2).flatten(2, 3)  # (B, T, model_dim)
        output = self.output_projection(attended)  # (B, T, model_dim)
        return {"query": query, "key": key, "value": value, "weights": weights, "output": output}
```

# 7. Production standards
- Settings in validated configs. No hardcoded paths or magic numbers.
- Use loguru, not print or `logging`. Save training logs to `<ckpt_dir>/train.log`.
- Raise specific exceptions with useful messages.
- Generate static synthetic data and offline tokenized/packed dataset and vision feature caches offline before training, with a seed and manifest; online post-training/evaluation rollouts (e.g., RLVR/GRPO generation) stay in `inference/` or `rl/` (`posttrain` and `evaluate`).
- Linting, type checking and tests that mirror the source layout.

# 8. Safety and verification
- BEFORE changing code, save outputs, losses and metrics for a fixed seed and batch.
- Keep registry keys, config formats, public commands and checkpoint keys compatible. Naming rules don't override this. If one must change, ask me first.
- Migrate one package at a time: update imports, test, compare, commit, continue.
- Moving code must not change cache paths, cache keys or manifests (offline tokenized/packed dataset caches and vision feature caches).
- Never push to main unless I ask.

# Done only when
- Every file in the refactor map has been moved or deliberately kept, with a reason.
- `nn/`, `losses/` and `metrics/` follow the structure rules.
- Tests and lint pass, configs build, checkpoints load and outputs match.
- README shows the folder tree, data flow and how to add a component.
- If section 9 is enabled, its recipes and logging tests pass.
- Tests from section 10 pass and section 11 has no open blocker or major finding.
Show the command output as proof, and list anything unfinished or untested.

# 9. Config-driven nodes
Start only after sections 1–8 pass. Prototype one model, show that it matches, then ask
before migrating the rest. Until then, existing standalone self-contained `StrictModel` YAML
configs and current output folders (`outputs/experiments/<tier>_<stage>/`) remain active,
while section 9.7 logging applies from section 1 onwards.

A node is one unit in the config. Block and model nodes may contain other nodes. Every node that passes data declares its inputs and
outputs, and nothing crosses a node boundary undeclared.
Names in the examples below are illustrative; use what fits the repo.
Where section 9 touches compatibility, section 8 wins.

## 9.1 Config layout
```text
configs/
  layers/          layer settings
  blocks/          nodes made of layers and blocks
  models/          nodes made of blocks (and sub-models)
  losses/          loss nodes, inputs and weights
  metrics/         metric nodes and inputs
  data/            datasets, generation, loaders
  processing/      preprocessing steps
  training/        optimizers, schedules and settings for pretrain, midtrain, posttrain
  visualization/   visualizer settings
  logging/         levels, intervals, rotation
  pipelines/       the order of stages for a run
  recipes/         one file per run: the only place where everything is combined
```

## 9.2 Registries and node contracts
Registries: LAYERS, BLOCKS, MODELS, LOSSES, METRICS, DATASETS, LOADERS, PROCESSORS,
GENERATORS, VISUALIZERS, OPTIMIZERS, SCHEDULES.
A `type` is either a registered class or a node defined in config.

### Hierarchy
| Node | Built from | Must not contain |
| --- | --- | --- |
| layer | nothing (a leaf: one registered class) | any node |
| block | layers, blocks | models |
| model | blocks, models | layers (see exception) |

- Data moves up one level at a time: layers build blocks, blocks build models.
- A registered block class follows the same rule in code and declares the same contract
  as a block defined in YAML.
- Exception: if wrapping an existing bare layer in a block would change checkpoint keys,
  the model lists that node under `direct_layers: [<node_name>]`. Any other layer inside
  a model raises `HierarchyError`.
- Losses and metrics sit outside this hierarchy. They read model outputs and batch fields.

### Ports
Each input and output is a port:

| Field | Meaning |
| --- | --- |
| name | input names match the `forward` parameter names |
| shape | symbols or integers, e.g. `[B, T, D]`; `[]` is a scalar; `...` is leading dims |
| dtype | `floating`, `int64` or `bool` (`floating` accepts fp32, bf16 and lower precision) |
| optional | default `false`; only an optional port may be absent or `None` |

- Layer, loss and metric contracts are declared on the class (`input_ports`,
  `output_ports`). Block and model contracts defined in YAML are declared in the YAML.
- Datasets and loaders declare the batch fields they produce, using the same port fields.
- A symbol means one size everywhere inside a node. Across a connection, the producer's
  and consumer's symbols must resolve to the same size.
- Symbols that come from settings are bound to them (`D` = `model_dim`).
- No implicit broadcasting, reshaping or casting between nodes. Add a layer that does it.
- A node with a variable number of inputs (e.g. `weighted_sum`) declares one variadic
  port; the config names each input.
- Return values are mapped to output ports without changing what callers receive: a
  tensor is the single port, a dict matches by key, a tuple follows declared port order.
  A missing or undeclared key or item is an error.
- Optimizers and schedules pass no data, so they have validated settings and no ports.

### References
- Inside a block or model, an input refers to `<parent_input>` or `<sibling>.<port>`.
- A node cannot reach into another node's children.
- `model.<port>` and `batch.<field>` are used only by losses and metrics.
- Every declared parent input must be used, and every declared parent output connected.

## 9.3 Model node (passes tensors)
A layer declares its contract on the class:
```python
@LAYERS.register("add")
class Add(nn.Module):
    """Element-wise sum of two tensors of identical shape."""

    input_ports = (PortSpec("left", ("B", "T", "D"), "floating"),
                   PortSpec("right", ("B", "T", "D"), "floating"))
    output_ports = (PortSpec("output", ("B", "T", "D"), "floating"),)
```
Blocks, models, losses and metrics are wired in config:
```yaml
blocks:
  patch_embedding:
    inputs:
      patches: {shape: [B, T, P], dtype: floating}
    nodes:
      embed: {type: linear_embedding, patch_dim: 48, model_dim: 64,
              inputs: {patches: patches}}
    outputs:
      tokens: {from: embed.output, shape: [B, T, D], dtype: floating}

  encoder_block:
    inputs:
      tokens: {shape: [B, T, D], dtype: floating}
    nodes:
      norm: {type: layer_norm, model_dim: 64, inputs: {tokens: tokens}}
      attention: {type: grouped_query_attention, model_dim: 64, num_heads: 4,
                  num_kv_heads: 2, inputs: {tokens: norm.output}}
      residual: {type: add, inputs: {left: tokens, right: attention.output}}
    outputs:
      tokens: {from: residual.output, shape: [B, T, D], dtype: floating}

models:
  classifier:
    inputs:
      patches: {shape: [B, T, P], dtype: floating}
    nodes:
      embed: {type: patch_embedding, inputs: {patches: patches}}
      encoder: {type: encoder_block, stack: 12,
                inputs: {tokens: embed.tokens}}
      head: {type: classifier_head, model_dim: 64, num_classes: 10,
             inputs: {tokens: encoder.tokens}}
    outputs:
      logits: {from: head.output, shape: [B, C], dtype: floating}
      encoder_tokens: {from: encoder.tokens, shape: [B, T, D], dtype: floating}

losses:
  classification: {type: cross_entropy,
                   inputs: {logits: model.logits, labels: batch.labels}}
  regularization: {type: l2_penalty,
                   inputs: {tokens: model.encoder_tokens}}
  total: {type: weighted_sum,
          inputs: {classification: losses.classification.output,
                   regularization: losses.regularization.output},
          weights: {classification: 1.0, regularization: 0.1}}

metrics:
  accuracy: {type: accuracy, inputs: {logits: model.logits, labels: batch.labels}}
```
- `model` means the model being trained or evaluated.
- `stack: N` chains N copies, feeding each output to the input with the same name. Those
  ports must match in name, shape and dtype. Other inputs go to every copy.
- Copies of a `stack` have separate weights. See "Stack and loop" below.
- Losses may feed into one another (for example into `total`). When using `total`, apply
  each weight only once there, so omit `weight` on the individual losses.
- Every metric must be registered in `METRICS` and selected in config, explicitly
  specifying which metrics are logged (e.g., console/`train.log`) and which are logged
  to TensorBoard.

### Sequential model definition (required format)
Every model config MUST follow the pattern of the reference example `helion_lm.yaml`
(reproduced below). Copy the pattern; the names and numbers belong to `helion_lm`.

1. `defaults` holds values shared by many nodes: `model_dim`, `vocab_size`,
   `max_seq_len`, `num_layers` and `positional_encoding`.
2. `blocks` defines each repeated block once. A transformer block lists its
   `operation_order` and the settings of each operation under `ops`.
3. A variant block names its `base` and lists only what differs under `overrides`.
4. `models` declares `init`, `inputs`, the ordered `sequence` and `outputs`.
5. N layers are one `sequence` entry with `stack: N` (separate weights) or `loop: N`
   (shared weights). Never write layers out one by one, and never use a bare `repeat`.
6. Flat hyperparameter configs (`type`, `num_layers`, `num_heads`, ...) are not allowed.
   Converting them is an approved config format change under section 8; checkpoint keys
   still follow 9.6.
7. Losses are in `configs/losses/` and must read every model output (see Outputs).

### Reference example (must stay in this file)
`configs/models/helion_lm.yaml`. This is the pattern for every sequence-block model. Copy
the structure; names and numbers belong to `helion_lm`. Never delete or shorten this example
when editing these rules; extend it instead (see below).

```yaml
# configs/models/helion_lm.yaml
defaults:               # filled into any node that takes the parameter and does not set it
  model_dim: 4096
  vocab_size: 65536
  max_seq_len: 4096
  num_layers: 32        # checked: unique layers in the sequence below (see Stack and loop)
  positional_encoding: {type: rope, theta: <from_code>}   # RoPE or ALiBi, built once, shared

blocks:
  dense_layer:
    type: transformer_layer
    operation_order: [norm, self_attn, norm, ffn]   # pre-norm, derived from the order
    ops:
      norm: {type: rms_norm, eps: <from_code>}
      self_attn:
        type: grouped_query_attention
        num_heads: 32
        num_kv_heads: 8
        is_causal: true
        qk_norm: {type: <from_code>, eps: <from_code>}
        bias: <from_code>
        dropout: 0.0
        # positional_encoding comes from defaults; set it here to override, null for none
      ffn: {type: swiglu_ffn, hidden_dim: 10944, bias: <from_code>, dropout: 0.0}

  moe_layer:            # same as dense_layer, different FFN
    base: dense_layer
    overrides:
      ops.ffn:
        type: moe_ffn   # outputs: output, aux_loss
        num_routed_experts: 384
        num_shared_experts: 1
        top_k: 6
        expert_hidden_dim: 1024
        router: {type: <from_code>, balancing: <from_code>}
        bias: <from_code>
        dropout: 0.0

models:
  helion_lm:
    init: {type: <from_code>, std: <from_code>}
    inputs:
      token_ids: {shape: [B, T], dtype: int64, max_size: {T: max_seq_len}}
      cache: {kind: state, optional: true}
    sequence:
      - {name: embed, type: token_embedding_block}   # absolute encodings would go here
      - {name: dense_layers, type: dense_layer, stack: 3}
      - {name: moe_layers, type: moe_layer, stack: 29, collect: [aux_loss]}
      - {name: final_norm, type: output_norm, eps: <from_code>}
      - {name: lm_head, type: lm_head, tie_embeddings: false, logit_softcap: null}
      - {name: mtp_head, type: mtp_head, num_offsets: 4,
         inputs: {tokens: final_norm.tokens}}   # branches off the norm, not lm_head
    outputs:
      logits: {from: lm_head.logits, shape: [B, T, V], dtype: floating}
      mtp_logits: {from: mtp_head.logits, shape: [B, T, M, V], dtype: floating}
      aux_loss: {from: moe_layers.aux_loss, shape: [L], dtype: floating}
      cache: {kind: state, optional: true}

losses:                 # configs/losses/, shown here so every model output has a reader
  next_token: {type: cross_entropy, inputs: {logits: model.logits, labels: batch.labels}}
  multi_token: {type: cross_entropy,
                inputs: {logits: model.mtp_logits, labels: batch.mtp_labels}}
  router: {type: mean, inputs: {values: model.aux_loss}}
  total:
    type: weighted_sum
    inputs:
      next_token: losses.next_token.output
      multi_token: losses.multi_token.output
      router: losses.router.output
    weights: {next_token: <from_code>, multi_token: <from_code>, router: <from_code>}
```

### Extending the example
Every new model starts from the reference example and changes only what differs.

| To add | Do this |
| --- | --- |
| A layer variant | New entry under `blocks` with `base` and `overrides` |
| A stack of layers | New `sequence` entry with `stack: N`; update `num_layers` |
| A looped (weight-shared) layer | New `sequence` entry with `loop: N`; see Stack and loop |
| Input injection in a loop | An injection op first in the loop body; see Input injection |
| A repeating pattern of different layers | A block whose body is a `sequence`, then `stack` or `loop` it |
| A different position encoding | Change `defaults.positional_encoding`, or set it on one attention op |
| Absolute position encoding | Set it on the `embed` entry and remove the default |
| Cross-attention | `operation_order` with `cross_attn`, plus `inputs: {context: <entry>.tokens}` |
| A head or extra output | New `sequence` entry, new `outputs` item, and a loss or metric that reads it |
| An auxiliary loss | Optional scalar port on the op, `collect` on the stack, a loss node that reads it |
| A new operation type | Register the class with its ports, then use it in `ops` |

An extension must still pass every rule below. If it needs something these rules do not
cover, stop and ask.

### Defaults
- `defaults` fills any node, including ops, that takes the parameter and does not set it.
  A node that sets it wins.
- `dropout`, `bias` and `eps` are NOT defaults. Set them on each op, so each layer type can
  be tuned (for example a different `dropout` for dense and MoE feed-forward ops).
- The resolved config printed at start and saved with each checkpoint shows every filled value.

### Operation order
- Each name in `operation_order` needs an entry in `ops`, and each entry must be used.
  A repeated name (`norm`) is one op with separate weights at each position.
- Whether the block is pre-norm or post-norm is derived from the order, never stated:
  - Pre-norm: every `self_attn`, `cross_attn` and `ffn` is directly preceded by a `norm`.
    The residual is taken from before that norm.
  - Post-norm: every one of them is directly followed by a `norm`. The residual is taken
    from the operation's input.
  - Any other order raises `ConfigSchemaError`. If a different layout is wanted
    (for example sandwich norm), stop and ask.
- Each of `self_attn`, `cross_attn` and `ffn` adds a residual. `norm` does not.
- `cross_attn` needs a `context` input; a block without `cross_attn` must not declare one.
- The resolved config prints the derived `norm_position`.

### Positional encoding
- RoPE and ALiBi act inside attention. Set them once in `defaults.positional_encoding`;
  every attention op that does not set `positional_encoding` takes it.
  ```yaml
  defaults:
    positional_encoding: {type: rope, theta: <from_code>}
  ```
- An attention op may set its own `positional_encoding` to override the default, or set
  `positional_encoding: null` for none (a layer without position encoding).
- The builder creates the tables (cos/sin for RoPE, slopes for ALiBi) once per distinct
  setting and shares them across all layers that use it, sliced to the current length and
  offset by the cache length. Per-layer copies of identical tables are an error in review.
- Tables hold no trainable weights. If the existing code saves them in the `state_dict`,
  keep that (same keys); otherwise register them as non-persistent buffers.
- Absolute encodings (learned or sinusoidal) are added to the embeddings. Configure them on
  the embedding entry, for example
  `{name: embed, type: token_embedding_block, positional_encoding: {type: learned}}`.
  A model uses one kind, not both.
- A mixed model (RoPE and absolute) or an encoding that is neither raises
  `ConfigSchemaError`.

### Sequence
- Entries run in list order. An entry's `tokens` input takes the `tokens` output of the
  nearest earlier entry that has one, or the model input of the same name for the first
  entry. Every other connection is written under `inputs` and may name any earlier entry.
- `stack: N` and `loop: N` chain N copies. Later entries see only the last copy's outputs,
  except for ports listed in `collect`.
- `collect: [<port>]` stacks that output from every copy into shape `[L]` plus the port's
  shape, `L` = N. Every copy must return it.
- A layer type that changes partway (dense, then mixture of experts) is two entries.
- An optional head is included by listing it and removed by deleting it. No `use_<head>`
  flags.
- `num_layers` must equal the number of unique layers (counted as in Stack and loop), or
  the config fails to load.
- Name the final norm entry `final_norm`, so it is not confused with the `norm` op.
- Weight tying: `tie_embeddings: true|false` on `lm_head` ties it to the `embed` entry and
  is the only tying flag. Any other tied pair is written as
  `tie_weights_with: <entry name>` (`null` means untied).

### Stack and loop
Repeating is always written as one of two keywords on a `sequence` entry. A bare `repeat`
raises `ConfigSchemaError` ("use `stack` or `loop`").

| Keyword | Meaning | Weights | Parameters | Compute |
| --- | --- | --- | --- | --- |
| `stack: N` | N different layers in a row | separate per copy | N x one layer | N x one layer |
| `loop: N` | the same layer applied N times | shared by all copies | 1 x one layer | N x one layer |

```text
stack: 3    tokens -> [layer 1] -> [layer 2] -> [layer 3] -> tokens   (3 sets of weights)
loop: 3     tokens -> [layer 1] -> [layer 1] -> [layer 1] -> tokens   (1 set of weights)
```
- An entry has `stack` or `loop`, never both. No keyword means one copy.
- The block's input and output ports must match in name, shape and dtype, because each
  output feeds the next copy. Other inputs go to every copy.
- Checkpoint keys: a stack keeps an index (`dense_layers.0...`); a loop has one set of keys
  with no index. Changing `stack` to `loop` changes keys, so ask first.
- Layer counting for `num_layers`: a stack counts N x the layers in its block, a loop counts
  1 x. A looped model may also set `effective_depth`, checked as N x the layers in the loop
  body, plus the unlooped layers.
- Each loop copy gets its own cache entry (same weights, different activations).
- `collect` works on both and gives shape `[N]` plus the port's shape.
- A variable iteration count (random depth, early exit) is a condition, so it stays in
  Python. YAML sets the maximum N. Passing the actual count adds a `forward` argument, so
  ask first (section 6).

To repeat a pattern of different layers, define a block whose body is a `sequence`. It
declares its own `inputs` and `outputs` like any block, and is then stacked or looped:
```yaml
blocks:
  dense_moe_pair:
    inputs: {tokens: {shape: [B, T, D], dtype: floating}}
    sequence:
      - {name: dense, type: dense_layer}
      - {name: moe, type: moe_layer}
    outputs:
      tokens: {from: moe.tokens, shape: [B, T, D], dtype: floating}
      aux_loss: {from: moe.aux_loss, shape: [], dtype: floating}
models:
  <model_name>:
    sequence:
      - {name: pairs, type: dense_moe_pair, stack: 16, collect: [aux_loss]}   # 32 layers
```
Looped example, one layer applied 12 times with tied embeddings:
```yaml
defaults: {model_dim: 768, num_layers: 1, effective_depth: 12}   # 1 unique layer
models:
  looped_lm:
    sequence:
      - {name: embed, type: token_embedding_block}
      - {name: shared_layers, type: dense_layer, loop: 12}
      - {name: final_norm, type: output_norm, eps: <from_code>}
      - {name: lm_head, type: lm_head, tie_embeddings: true}
```
Recurrent-depth models (prelude, looped core, coda) add input injection; see Input
injection below.

### Input injection (looped and recurrent-depth models)
A looped model feeds its own output back in. To stop the state drifting and the original
input being forgotten, every iteration also receives the fixed input `x0` (the prelude
output) through an injection op. The injection op is the first entry of the loop body, so
it runs on every iteration, including the first.

Contract shared by all injection ops, so that swapping one for another is a one-line change:

| Port | Name | Shape | Dtype |
| --- | --- | --- | --- |
| input | `state` (recurrent state, `h` or `s`) | `[B, T, D]` | floating |
| input | `input` (fixed input `x0`) | `[B, T, D]` | floating |
| output | `tokens` | `[B, T, D]` | floating |

`state` and `input` must have the same shape, or `ShapeMismatchError` is raised at load.
The output is named `tokens`, so the next entry in the body chains to it automatically.

| `type` | Formula | Learned parameters | Settings |
| --- | --- | --- | --- |
| `concat_projection` (Huginn) | `u = W_p [state, input]`, `W_p`: 2D to D | 2D x D, plus D with bias | `bias` |
| `normalized_add` (Dory 1.0) | `u = N(state + input)`, `N` = L2 norm over D | none | `eps`, `scale` |
| `gated_interpolation` | `g = sigmoid(W_g [state, input])`, `u = g * state + (1 - g) * input` | 2D x D, plus D with bias | `bias` |

- Each is one registered layer in LAYERS, one class per file. Set `bias`, `eps` and
  `scale` on the op, each from the code (`<from_code>`).
- `normalized_add` also normalizes after the block (`s = N(F(u))`). A body that uses it
  ends with an `l2_norm` entry. The other two add no output norm unless the code has one.
- `gated_interpolation`: the gate is per element in [0, 1]. Its test checks the range.
- Loop semantics: on the first iteration `state` takes the entry's `inputs` value; on later
  iterations it takes the previous iteration's `state` output. `input` goes to every
  iteration unchanged.
- The initial state is the prelude output unless the code uses something else. Random
  initial state uses the random generator and changes random state, so ask first.
- Truncated backpropagation, detaching the state between iterations, and a variable
  iteration count are training or Python logic. Do not put them in YAML; ask first.
- Injection weights are saved under the loop entry (`core.inject.*`). A loop has one set,
  with no iteration index.

```yaml
# Recurrent-depth model: prelude, looped core with input injection, coda.
# Illustrative sizes: unique layers 2 + 4 + 2 = 8, effective depth 2 + 8 x 4 + 2 = 36.
defaults:
  model_dim: 4096
  num_layers: 8
  effective_depth: 36

blocks:
  recurrent_core:
    inputs:
      state: {shape: [B, T, D], dtype: floating}   # carried from one iteration to the next
      input: {shape: [B, T, D], dtype: floating}   # fixed prelude output, same every time
    sequence:
      - {name: inject, type: normalized_add, eps: <from_code>, scale: <from_code>,
         inputs: {state: state, input: input}}     # swap type to change the method
      - {name: layers, type: dense_layer, stack: 4}
      - {name: state_norm, type: l2_norm, eps: <from_code>, scale: <from_code>}
    outputs:
      state: {from: state_norm.tokens, shape: [B, T, D], dtype: floating}

models:
  recurrent_lm:
    inputs:
      token_ids: {shape: [B, T], dtype: int64, max_size: {T: max_seq_len}}
    sequence:
      - {name: embed, type: token_embedding_block}
      - {name: prelude, type: dense_layer, stack: 2}
      - {name: core, type: recurrent_core, loop: 8,
         inputs: {state: prelude.tokens, input: prelude.tokens}}
      - {name: coda, type: dense_layer, stack: 2, inputs: {tokens: core.state}}
      - {name: final_norm, type: output_norm, eps: <from_code>}
      - {name: lm_head, type: lm_head, tie_embeddings: true}
    outputs:
      logits: {from: lm_head.logits, shape: [B, T, V], dtype: floating}
```
For the other two methods, change only the `inject` entry (and drop `state_norm` if the
code has none):
```yaml
      - {name: inject, type: concat_projection, bias: <from_code>,
         inputs: {state: state, input: input}}              # Huginn
      - {name: inject, type: gated_interpolation, bias: <from_code>,
         inputs: {state: state, input: input}}              # gated
```
Injection tests: output shape; `normalized_add` output has the configured norm over D;
`gated_interpolation` gate within [0, 1] and output equal to `state` when the gate is 1 and
`input` when it is 0; parameter counts match the table; a fixed seed gives the same output.

### Settings, state and outputs
- Every constructor argument is set in YAML or listed in the node's `intentional_defaults`;
  anything else raises `ConfigSchemaError`.
- A leftover `<from_code>` raises `ConfigSchemaError`. The agent replaces each one with the
  value the code uses now and asks if the code has none.
- A language model states `is_causal` on its attention ops.
- `init` on a model sets weight initialization (`type`, `std`).
- Mixture-of-experts ops declare `router` (`type`, `balancing`) and output `aux_loss`, an
  optional scalar port. It is declared on every node it passes through and reaches the
  model outputs through `collect`.
- Every model output must be read by a loss, a metric or the caller. An unread auxiliary
  loss trains nothing and is a load error. Loss weights are applied once, in `total`.
- A `kind: state` port (key-value cache) is per copy and not chained. Each layer gets and
  returns its own key and value, `[B, K, S, E]` (`K` key-value heads, `S` cached length,
  `E` head size). It is optional and absent in training. Keep the existing cache object and
  generation API.
- `max_size: {T: max_seq_len}` limits a dimension. With a cache, `S + T` must not exceed
  it. Exceeding it raises `ShapeMismatchError`.

Ports of the blocks in the example:

| Block | Inputs | Outputs |
| --- | --- | --- |
| `token_embedding_block` | `token_ids` `[B, T]` int64 | `tokens` `[B, T, D]` |
| `transformer_layer` | `tokens` `[B, T, D]`; optional `context` `[B, N, D]`, `cache` | `tokens` `[B, T, D]`; optional `aux_loss` `[]`, `cache` |
| `output_norm` | `tokens` `[B, T, D]` | `tokens` `[B, T, D]` |
| `lm_head` | `tokens` `[B, T, D]` | `logits` `[B, T, V]` |
| `mtp_head` | `tokens` `[B, T, D]` | `logits` `[B, T, M, V]` |

`D` = `model_dim`, `V` = `vocab_size`, `M` = `num_offsets`, `T` is at most `max_seq_len`.
All outputs and non-id inputs are `floating`.

A decoder block with cross-attention (post-norm), repeated and connected to an encoder:
```yaml
blocks:
  decoder_layer:
    type: transformer_layer
    operation_order: [self_attn, norm, cross_attn, norm, ffn, norm]
    ops: <settings for self_attn, cross_attn, ffn and norm>
models:
  <model_name>:
    sequence:
      - {name: encoder, type: <encoder_block>, stack: 6}
      - {name: decoder, type: decoder_layer, stack: 6,
         inputs: {context: encoder.tokens}}
```

## 9.4 Pipeline node (passes files)
```yaml
pipeline:
  generate:   {enabled: false}
  preprocess: {after: [generate]}
  pretrain:   {after: [preprocess]}
  midtrain:   {after: [pretrain]}
  posttrain:  {after: [midtrain]}
  evaluate:   {after: [posttrain]}
  visualize:  {after: [evaluate]}
```
- `generate` and `preprocess` cover every dataset named in the recipe, including
  evaluation data, and finish before training starts.
- `pretrain`, `midtrain` and `posttrain` are optional. Include only the stages the repo
  has. A stage runs after the nearest enabled stage before it.
- A disabled stage is skipped. Later stages use its existing files where needed, and fail
  with a clear message if they are missing.
- Data loading happens inside the training and evaluation stages.
- Each stage declares its file inputs and outputs, and checks them at start and end:

| Stage | Inputs | Outputs |
| --- | --- | --- |
| generate | generator settings, seed | dataset, manifest |
| preprocess | datasets | caches, manifest |
| pretrain, midtrain, posttrain | dataset or cache manifests, `init_from` checkpoint if set | checkpoint, resolved recipe |
| evaluate | checkpoint, evaluation data | metrics file |
| visualize | checkpoint, visualization data | images, videos |

## 9.5 Recipes (the single place of combination)
A recipe names what to use. Definitions stay in their own folders.
```yaml
# configs/recipes/<recipe_name>.yaml
pipeline: <pipeline_name>
logging: <logging_config>
seed: 42
stages:
  pretrain:
    model: <pretrain_model>
    data: <pretrain_data>
    processing: <pretrain_processing>
    losses: [<pretrain_loss>]
    metrics: [<pretrain_metric>]
    training: <pretrain_training>
    init_from: null
  midtrain:
    model: <midtrain_model>
    data: <midtrain_data>
    processing: <midtrain_processing>
    losses: [<midtrain_loss>]
    metrics: [<midtrain_metric>]
    training: <midtrain_training>
    init_from: pretrain
  posttrain:
    model: <posttrain_model>
    data: <posttrain_data>
    processing: <posttrain_processing>
    losses: [<posttrain_loss>]
    metrics: [<posttrain_metric>]
    training: <posttrain_training>
    init_from: midtrain
evaluation:
  checkpoint: posttrain
  data: <eval_data>
  processing: <eval_processing>
  metrics: [<eval_metric>]
visualization: [<visualizer_name>]
```
A variant recipe changes only what differs:
```yaml
base: <recipe_name>.yaml
overrides:
  seed: 7
  stages.posttrain.training: <other_training>
```
- One command runs a recipe: `python -m helion.cli.run --config <recipe path>`.
- Only this entry point reads recipes and assembles the run.
- Each stage sets its own trainable and frozen parts in its training config.
- Stage outputs go to `<output_root>/<recipe_name>/<stage>/`. A stage name in `init_from`
  or `evaluation.checkpoint` means the final checkpoint there. To reuse one from another
  recipe, give its path.
- `init_from` takes a stage name, a checkpoint path or null. It loads weights only.
  Report unmatched weights.
- `evaluation.checkpoint` takes a stage name or a checkpoint path. The model is the one
  saved with that checkpoint.
- `--resume <checkpoint>` continues an interrupted stage, restoring weights, optimizer,
  schedule, step and random state.
- Save the fully resolved recipe next to each checkpoint.

## 9.6 Validation, errors and compatibility

### When checks run
1. **Load** (before any data or weights): schema, unknown or misspelled keys, duplicate
   YAML keys, unknown types, hierarchy, missing or extra inputs, bad references, cycles,
   and shape and dtype mismatches that can be resolved from config.
2. **Build:** each class's ports and settings agree with how it is wired.
3. **Run:** every call checks actual inputs and outputs of every node against its ports.

All stages in a recipe pass load and build checks, including data → model → loss and
metric connections, before the first stage runs.

### Errors
All inherit from `NodeError`, one class per file in `core/errors/`. Never warn and continue.

| Exception | Raised when |
| --- | --- |
| `ConfigSchemaError` | a key is unknown, misspelled, duplicated or has a bad value |
| `UnknownTypeError` | `type` is neither registered nor defined in config |
| `DuplicateNameError` | a name is registered or defined twice |
| `HierarchyError` | a node contains a level it must not |
| `MissingInputError` | a required input is not connected or is absent at run time |
| `UnexpectedInputError` | an input is not declared by the node |
| `UnknownReferenceError` | a reference names a node or port that does not exist |
| `CycleError` | nodes depend on each other in a loop |
| `ShapeMismatchError` | rank or size differs from the port or the connected node |
| `DTypeMismatchError` | dtype family differs from the port |
| `OutputContractError` | returned keys or items differ from the declared outputs |

Each message states the node path, port, expected value, received value and source node:
```text
ShapeMismatchError: classifier.encoder.0.residual, input 'right': expected [B, T, D=64]
from attention.output, got [8, 196, 32]
```
Raise and do not log at the raise site; the entry point logs each exception once (9.7).

### Rules that protect the other sections
- Run-time checks read shape and dtype only, never tensor values, so they add no device
  sync and do not change outputs, gradients or random state (section 8).
- Attach checks with forward hooks, not wrapper modules, so checkpoint keys do not change.
- Contracts do not change `forward` signatures or return types (section 6).
- Name nodes after the existing submodule attributes and build them in the existing order.
  Node names and stack indices become checkpoint keys, and order affects seeded
  initialization. If a key must change, ask first and provide a key-mapping script.
- YAML describes wiring and contracts only. Loops, sampling and conditionals stay in
  Python. `stack`, `loop`, `sequence` and
  `operation_order` are the only wiring shorthands.
- Outputs must match the current code for a fixed seed and the same weights.

### Tests (written as section 10 sets out)
- One invalid config or call for each exception in the table, checking type and node path.
- Contract checks leave outputs, gradients and `state_dict` keys unchanged.

# 10. Testing by an independent agent
Sections 10 and 11 apply to non-trivial changes, as defined under Spec-Driven Development.
If separate agents aren't available, stop and tell me. The coding agent writes tests only if I approve it for that task.
Roles: coding agent, test agent and review agent. Each is a different model with its own
session. This overrides any earlier instruction for the coding agent to write tests.
An orchestrator (a script or me) controls file access and passes work between them.

## 10.0 Order of work
1. I approve the spec.
2. Before any code change, a script records reference inputs, weights, outputs, losses and
   metrics from the old code.
3. The coding agent defines the interfaces (including an old → new name map); a script extracts the stubs.
4. The test agent writes tests from the spec and stubs.
5. Behaviour tests must pass on the old code (through the name map) where the behaviour
   already exists. Resolve failures before continuing.
6. The coding agent implements, the runner tests, then the review agent reviews.
Repeat steps 3–6 for each package.

## 10.1 What the test agent sees
- Allowed: the task prompt, approved spec, config schemas, paper references, and generated
  stubs (file, class and function names, signatures, types, shapes, public docstrings,
  declared exceptions).
- Not allowed: function or class bodies, the coding agent's thinking, chat, plans, commit
  messages or explanations.
- A script generates the stubs. The test agent works in a workspace without the source.
- Docstrings are claims by the coding agent. Where they conflict with the spec, the spec
  wins and the conflict is reported.
- If the expected behaviour is unclear, it asks me. It never guesses from names.

## 10.2 What it writes
- Unit, integration and end-to-end tests, mirroring the source layout.
- For each public component: normal cases, edge cases, invalid inputs and errors.
- Behaviour checks, not only shapes: hand-worked values, invariants, gradient flow,
  determinism, checkpoint round trips and causality where the spec requires it.
- The logging tests in 9.7 and the regression tests for section 8, using the references
  recorded from the old code.
- Each test cites the requirement it checks. Fixed seeds, small CPU inputs, no network.
- State numerical tolerances and why. Mark GPU and slow tests separately.
- A held-out set of behaviour tests that the coding agent never sees.

## 10.3 Running and failures
- A separate runner executes the tests against the real code.
- The coding agent may read the visible tests and failures but never edit, skip or delete
  a test, or add code that only serves to pass one.
- For held-out tests, it receives only the failed requirement and the error type.
- Test files are read-only to the coding agent, and the runner verifies they are unchanged.
- If it believes a test is wrong, it states why. The test agent decides from the spec;
  if still disputed, I decide.
- A flaky test is a failure. The test agent fixes it; retries don't count as passing.

# 11. Independent review
If a separate review agent isn't available, stop and tell me.
The review agent is a different model from both other agents, in a fresh session.

## 11.1 What it sees
- Allowed: the task prompt, approved spec, these rules, the code, diff, tests (including
  held-out tests) and configs.
- Not allowed: other agents' thinking, chats, plans, commit messages or self-assessments.
- Code comments and docstrings are claims to verify, not evidence.

## 11.2 What it does
- Runs tests, lint, type checks and config builds itself. It trusts no reported result.
- Reviews in this order: correctness, behaviour changes, data leakage, checkpoint and
  cache compatibility, test strength, design, readability.
- Checks test strength by breaking important logic in a scratch copy and confirming
  that a test fails.
- Checks every requirement in the spec has code and a test.
- Reports each finding with severity (blocker, major, minor), file and line, evidence
  and the rule broken.
- Does not edit code or tests.

## 11.3 Sign-off
- Code findings go to the coding agent, test gaps to the test agent. Only the finding is
  passed on, not the reviewer's reasoning beyond its evidence.
- The reviewer rechecks the fixes. No merge with an open blocker or major finding.
- After three rounds without agreement, stop and ask me.
- Record the model used for each role, test results and open minor findings.
- Final approval to merge is mine.

# Commercial Permissive Data & Library Licensing Policy (Mandatory for All Agents)
1. **Training Datasets:** Every dataset and record included in a Helion training mix must permit unrestricted commercial model training and deployment.
   - **Allowed (zero-restriction):** `cc0` (`CC0-1.0`), `public-domain`, `0bsd`, `mit`, `apache-2.0`, `bsd-2-clause`, `bsd-3-clause`, `isc`, `unlicense`, `zlib`, `pddl`.
   - **Allowed with attribution tracking:** `odc-by` (`ODC-By-1.0`) and `cc-by-4.0` (`CC-BY-4.0` / `CC-BY-3.0`) only when explicitly recorded in `NOTICE.md`.
   - **Strictly forbidden in training mixes:** `CC-BY-NC*`, `CC-BY-SA*`, `GPL*`, `AGPL*`, `LGPL*`, empty/unknown licenses, and gated non-commercial terms. Per-file license filtering (`LicensePolicy` + `LicenseFilter`) is mandatory on mixed-license corpora such as `common_corpus`, `mixturevitae`, `stackv2_edu_filtered`, and `the-stack-dedup`.
   - **Evaluation-only datasets:** Share-alike benchmarks such as `ARC` (`CC-BY-SA`) may be used for evaluation only and must NEVER enter training mixes.
2. **Third-Party Python Libraries:** Every dependency added to `pyproject.toml` must use a commercial-friendly permissive license (`MIT`, `Apache-2.0`, `BSD-2-Clause`, `BSD-3-Clause`, `PSF-2.0`, or `ISC`). Copyleft dependencies (`GPL*`, `AGPL*`, `SSPL*`) are forbidden.

## Subagent Model Assignment

When delegating work to subagents:
- **Implementation:** use **`Gemini Helium (Medium)`**
- **Test cases:** use **`Gemini Neon (Low)`**
- **Code review:** use **`Gemini Hydrogen (Medium)`**

## Branch & PR Workflow

- **One branch & one PR per new task:** Always create a new git branch (e.g., `feat/<topic>`, `fix/<topic>`, `docs/<topic>`) and open a new Pull Request against `main` (or the explicitly named base branch). Never keep reusing or appending unrelated tasks onto an already-open branch/PR unless the user explicitly asks to.
- **Stay on the new branch:** After creating a branch (or merging its PR), stay on that branch — do not automatically switch back to `main` unless the user explicitly asks.
- Never push directly to `main` or merge a PR without explicit user approval.

## README Style Guide

Follow the clean, developer-first README structure modeled on [ahmedtaha100/MoR](https://github.com/ahmedtaha100/MoR/blob/main/README.md) whenever creating or updating `README.md`:
1. **Title & concise summary:** `# <Name>` + 1-sentence description (+ badges / hero visual if available).
2. **Overview:** 3 crisp bold bullet points summarizing what the system enables.
3. **Architecture:** Clean box-drawing ASCII diagram (`┌─┐ │ └─┘`) so it renders identically in GitHub, editors, and terminals.
4. **Features:** Grouped bold bullet lists (variants, core mechanisms, components, infrastructure).
5. **Installation:** Minimal reproducible setup commands.
6. **Quick Start:** Separate concise subsections (`Training`, `Recipes / CLI`, `Loading a Model in Python`).
7. **Project Structure:** Annotated ASCII directory tree (`├──`, `└──` with inline `# comments`).
8. **Configuration:** Compact Markdown table of model configs + `Key Hyperparameters` bullet list.
9. **Testing:** Exact lint, type-check, and pytest commands.
10. **References & Related Work** and **License**.

