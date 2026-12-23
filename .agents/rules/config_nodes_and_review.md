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
      encoder: {type: encoder_block, repeat: 12, share_weights: false,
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
- `repeat` chains copies, feeding each output to the input with the same name. Those
  ports must match in name, shape and dtype. Other inputs go to every copy.
- Copies have separate weights unless `share_weights: true`.
- Losses may feed into one another (for example into `total`). When using `total`, apply
  each weight only once there, so omit `weight` on the individual losses.
- Every metric must be registered in `METRICS` and selected in config, explicitly
  specifying which metrics are logged (e.g., console/`train.log`) and which are logged
  to TensorBoard.

### Sequential model definition (required format)
Every model config MUST follow the pattern of the reference example below:

1. `defaults` holds shared values automatically filled into any node that accepts that
   parameter; resolved configs saved with checkpoints show them filled in. (`vars` with
   `${name}` may also be used when explicit interpolation is preferred.)
2. `blocks` defines each repeated block once. A transformer block explicitly declares
   `norm_position: pre | post` (never guessed from the order) and lists its
   `operation_order`, with the settings for each operation under `ops` (including explicit
   `eps` and `theta` copied from code — no hardcoded magic numbers).
3. A variant block names its `base` and lists only what differs under `overrides`.
4. `models` declares `inputs`, the ordered `sequence` and `outputs`.
5. A stack is one `sequence` entry with `repeat`. Do not write the layers out one by one.
   When a repeated block emits per-layer values (e.g. MoE `aux_loss`), add
   `collect: [aux_loss]` so all `L = repeat` values are stacked into shape `[L]` instead
   of keeping only the last copy's output.
6. A flat list of hyperparameters (`type`, `num_layers`, `num_heads`, ...) is not allowed.
   Converting existing flat model configs is an approved config format change under
   section 8; checkpoint keys still follow 9.6.

The pattern is required; the names and numbers belong to `helion_lm` and change per model.

Reference example, `configs/models/helion_lm.yaml`:
```yaml
# configs/models/helion_lm.yaml
defaults:               # filled into any node that takes this parameter
  model_dim: 4096
  vocab_size: 65536

blocks:
  dense_layer:
    type: transformer_layer
    norm_position: pre          # stated, not guessed from the order
    operation_order: [norm, self_attn, norm, ffn]
    ops:
      norm: {type: rms_norm, eps: 1.0e-6}
      self_attn:
        type: grouped_query_attention
        num_heads: 32
        num_kv_heads: 8
        use_qk_norm: true
        dropout: 0.0
        positional_encoding: {type: rope, max_seq_len: 4096, theta: 10000.0}
      ffn: {type: swiglu_ffn, hidden_dim: 10944, dropout: 0.0}

  moe_layer:
    base: dense_layer
    overrides:
      ops.ffn:
        type: moe_ffn
        num_routed_experts: 384
        num_shared_experts: 1
        top_k: 6
        expert_hidden_dim: 1024
        dropout: 0.0

models:
  helion_lm:
    inputs:
      token_ids: {shape: [B, T], dtype: int64}
    sequence:
      - {name: embed, type: token_embedding_block}
      - {name: dense_layers, type: dense_layer, repeat: 3}
      - {name: moe_layers, type: moe_layer, repeat: 29, collect: [aux_loss]}
      - {name: norm, type: output_norm}
      - {name: lm_head, type: lm_head, tie_embeddings: false, logit_softcap: null}
      - {name: mtp_head, type: mtp_head, num_offsets: 4, inputs: {tokens: norm.tokens}}
    outputs:
      logits: {from: lm_head.logits, shape: [B, T, V], dtype: floating}
      mtp_logits: {from: mtp_head.logits, shape: [B, T, M, V], dtype: floating}
      aux_loss: {from: moe_layers.aux_loss, shape: [L], dtype: floating}
```

- **`collect`** stacks one output from every copy, so `L` is 29. `moe_layer` must also
  declare `aux_loss` as an output. Drop both lines if your code has no such loss.
- **`defaults`** removes repeated `model_dim` and `vocab_size` lines; saved resolved
  configs show them filled in.
- **`norm_position`** prevents a reordered `operation_order` from silently changing where
  the residual is taken.
- **`eps` and `theta`** must be set explicitly from code (Section 7 bans hardcoded values).

Ports of the blocks in the example:

| Block | Inputs | Outputs |
| --- | --- | --- |
| `token_embedding_block` | `token_ids` `[B, T]` int64 | `tokens` `[B, T, D]` |
| `transformer_layer` | `tokens` `[B, T, D]`; `context` `[B, S, D]` only with `cross_attn` | `tokens` `[B, T, D]` (+ `aux_loss` `[]` if emitted) |
| `output_norm` | `tokens` `[B, T, D]` | `tokens` `[B, T, D]` |
| `lm_head` | `tokens` `[B, T, D]` | `logits` `[B, T, V]` |
| `mtp_head` | `tokens` `[B, T, D]` | `logits` `[B, T, M, V]` |

`D` = `model_dim`, `V` = `vocab_size`, `M` = `num_offsets`, `L` = `repeat`, and `T` is at most
`max_seq_len`. All outputs and non-id inputs are `floating`.

A block with cross-attention, repeated and connected to another block:
```yaml
blocks:
  decoder_layer:
    type: transformer_layer
    norm_position: post
    operation_order: [self_attn, norm, cross_attn, norm, ffn, norm]
    ops: <settings for self_attn, cross_attn, ffn and norm>

models:
  <model_name>:
    sequence:
      - name: encoder
        type: <encoder_block>
        repeat: 6
      - name: decoder
        type: decoder_layer
        repeat: 6
        inputs:
          tokens: <query_block>.tokens
          context: encoder.tokens
```

Sequence rules
- Blocks run in list order. A block's `tokens` input takes the previous block's `tokens`
  output, or the model input of the same name for the first block. Every other connection
  is written under `inputs` and may name any earlier block.
- `repeat: N` chains N copies with separate weights. Other blocks see only the last
  copy's outputs unless a port is listed under `collect: [<port>, ...]`, which stacks
  that port across all N copies into shape `[N, ...]`.
- A layer type that changes partway (dense, then mixture of experts) is two entries.
- An optional head is included by listing it and removed by deleting it, with no
  `use_<head>` flag.

Operation order rules
- `norm_position: pre | post` is required on every `transformer_layer` block; missing or
  invalid values raise `ConfigSchemaError`.
- Each name in `operation_order` needs an entry in `ops`, and each entry must be used.
  A repeated name (`norm`) gets separate weights at each position.
- `self_attn`, `cross_attn` and `ffn` add a residual. When `norm_position: pre`, it is
  the stream from before that operation's norm; when `norm_position: post`, it is the
  operation's direct input.
- Positional encoding that acts inside attention, such as RoPE (rotary position
  embedding), is a setting of the attention op (with explicit `max_seq_len` and `theta`),
  not a step in the order.
- `transformer_layer` expands `operation_order` into nodes, so the 9.2 contracts and 9.6
  checks apply to every operation.
- `defaults` auto-fills matching constructor parameters on any node that accepts them,
  and resolved configs record the filled-in values. `vars` with `${name}` also remains
  supported; an unknown variable raises `ConfigSchemaError`.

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
  Node names and repeat indices become checkpoint keys, and order affects seeded
  initialization. If a key must change, ask first and provide a key-mapping script.
- YAML describes wiring and contracts only. Loops, sampling and conditionals stay in
  Python. `repeat`, `sequence` and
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
