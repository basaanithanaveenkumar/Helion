---
name: helion-dev
description: Development commands, repository layout, Section 9 recipe workflow, and testing rules for Helion.
---

# Helion Development Skill

## Key Commands
```bash
# Lint, type-check, and run visible + held-out tests
.venv/bin/ruff check src tests
.venv/bin/mypy src
.venv/bin/pytest -q

# Run a Section 9 recipe (or variant recipe with base:/overrides:)
python -m helion.cli.run --config configs/recipes/pretrain.yaml
python -m helion.cli.run --config configs/recipes/example_custom.yaml --resume <ckpt>

# Tokenizer workflows (train / stage-1 study / pack)
.venv/bin/helion-tokenizer study --config configs/tokenizer/stage1_study.yaml

# Cloud launchers (dry-run safe)
.venv/bin/helion-cloud launch --config configs/cloud/gcp.yaml --dry-run
.venv/bin/helion-colab launch --config configs/cloud/colab.yaml --dry-run
```

## Rules Summary
- Package name: `helion` (`src/helion/`), CLI prefix: `helion-*`.
- One class per file (`<= 200` lines/file, `<= 40` lines/function), strict 1-to-1 mirrored tests under `tests/`.
- `forward()` uses numbered steps, one operation per line, inline explanations, and tensor shape comments on every tensor line.
- Every metric is registered in `METRICS` and explicitly selects `log_console` and `log_tensorboard` in YAML.
- Use `loguru` only (`ExceptionHandler` logs once at CLI entry points); raise specific `NodeError` subclasses without logging at the raise site.
- Ask clarifying questions **one by one**, never in a group.
- Commercial permissive data & library licenses only (see `AGENTS.md` and `NOTICE.md`).
- Sections 9–11 config-driven nodes, independent testing, and independent review live in `.agents/rules/config_nodes_and_review.md` (symlinked at `.claude/rules/config_nodes_and_review.md`).
