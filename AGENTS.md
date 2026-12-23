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
15. **Licenses:** pick MIT or Apache licensed libraries only.
16. **Readable code, no AI slop:** a human can follow it, with comments that explain the steps one by one.

When this spec conflicts with Simplicity First, keep the logic simple and keep the structure rules (one class per file, registries, tests).

## Helion project rules

- Project/CLI suite is **Helion** (`helion-*`), Python package name is `helion` (`src/helion/`, imports `from helion...`, CLI entry points `helion-*` / `python -m helion.cli.run`).
- Scope: frontier ML models with an **LLM** at the base, cleanly extensible to **VLM** (vision encoders, multimodal projectors/connectors, image/video processors, multimodal datasets, and VLM model families) without introducing vision-only dependencies into base LLM modules.
- Push to `main` only when the user explicitly asks.
- Code style: one class per file, SOLID, docstrings, step-by-step `forward` with a shape comment on every tensor line.
- Layers: `nn/layers` never imports `nn/blocks` or `nn/models`; `nn/blocks` never imports `nn/models`; `nn`, `losses`, and `metrics` never import `training`, `evaluation`, `inference`, or `rl`; if online RL post-training (e.g., RLVR/GRPO) is added, `rl` contains only RL algorithms/policies/rewards/pipelines.
- Use loguru for logging, validated YAML configs (`configs/` — standalone `StrictModel` configs until Section 9 migration, then `configs/recipes/` with `base:`/`overrides:`), registries for every component listed in item 14, and MIT/Apache libraries only.
- Project skills and workflow notes live under `.agents/skills/` (and `.claude/skills/` when used).

## Spec-Driven Development

**Write the spec before the code. If the spec has a hole, ask. Don't guess.**

Before building anything non-trivial (a feature, module, notebook, pipeline or refactor), check that the request answers all five questions:

1. **What is it?** The thing being built, in one or two sentences.
2. **Who is it for?** The user or system that will use it.
3. **What is it not?** The non-goals and out-of-scope items.
4. **What does done look like?** Observable, checkable criteria (tests that pass, outputs produced, numbers reached).
5. **What feature do I want in this?** The specific capabilities it must have.

Rules:
- If any answer is missing or vague, stop and ask for exactly the missing ones, in a single message. Don't ask about the ones already answered.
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
- Register every layer, block, model, loss, metric, dataset, loader, preprocessor, generator, visualizer, optimizer and schedule.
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

# 9–11. Config-driven nodes, Independent testing & Independent review
Sections 9, 10, and 11 live in `.agents/rules/config_nodes_and_review.md` (auto-loaded by Antigravity and Claude Code via `.claude/rules/`; all other agents MUST read `.agents/rules/config_nodes_and_review.md` before starting non-trivial changes or Section 9–11 tasks).

# Commercial Permissive Data & Library Licensing Policy (Mandatory for All Agents)
1. **Training Datasets:** Every dataset and record included in a Helion training mix must permit unrestricted commercial model training and deployment.
   - **Allowed (zero-restriction):** `cc0` (`CC0-1.0`), `public-domain`, `0bsd`, `mit`, `apache-2.0`, `bsd-2-clause`, `bsd-3-clause`, `isc`, `unlicense`, `zlib`, `pddl`.
   - **Allowed with attribution tracking:** `odc-by` (`ODC-By-1.0`) and `cc-by-4.0` (`CC-BY-4.0` / `CC-BY-3.0`) only when explicitly recorded in `NOTICE.md`.
   - **Strictly forbidden in training mixes:** `CC-BY-NC*`, `CC-BY-SA*`, `GPL*`, `AGPL*`, `LGPL*`, empty/unknown licenses, and gated non-commercial terms. Per-file license filtering (`LicensePolicy` + `LicenseFilter`) is mandatory on mixed-license corpora such as `common_corpus`, `mixturevitae`, `stackv2_edu_filtered`, and `the-stack-dedup`.
   - **Evaluation-only datasets:** Share-alike benchmarks such as `ARC` (`CC-BY-SA`) may be used for evaluation only and must NEVER enter training mixes.
2. **Third-Party Python Libraries:** Every dependency added to `pyproject.toml` must use a commercial-friendly permissive license (`MIT`, `Apache-2.0`, `BSD-2-Clause`, `BSD-3-Clause`, `PSF-2.0`, or `ISC`). Copyleft dependencies (`GPL*`, `AGPL*`, `SSPL*`) are forbidden.
