"""CLI tests for helion-tokenizer entry point (docs/specs/llm_pretrain.md §4 & §5 M4)."""

import importlib
import inspect
import json
import pkgutil
from pathlib import Path
from typing import Any

import pytest
import yaml

import helion.data
import helion.evaluation
from helion.cli.tokenizer import main
from helion.core.errors.node_error import NodeError


def _discover_class(root_pkg: Any, class_name: str) -> type[Any]:
    """Locate a class by name inside root_pkg submodules."""
    for mod_info in pkgutil.walk_packages(root_pkg.__path__, root_pkg.__name__ + "."):
        module = importlib.import_module(mod_info.name)
        if hasattr(module, class_name):
            return getattr(module, class_name)
    raise LookupError(class_name)


def _write_local_domain_files(tmp_path: Path) -> dict[str, str]:
    """Write unique non-empty local domain .txt files for Stage 1 study."""
    domain_lines = {
        "english": [f"English unique paragraph #{i}: clear natural prose." for i in range(12)],
        "code": [f"def unique_func_{i}(arg): return arg * {i + 2} + 1" for i in range(12)],
        "math": [f"Lemma {i}: identity ({i + 3}) * ({i + 4}) / 2 = sum." for i in range(12)],
    }
    paths: dict[str, str] = {}
    for domain, lines in domain_lines.items():
        domain_file = tmp_path / f"{domain}.txt"
        domain_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
        paths[domain] = str(domain_file)
    return paths


def _run_study_with_leakage_spy(
    cfg_path: Path,
    out_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, Any]:
    """Execute helion-tokenizer study while asserting disjoint train vs held-out texts."""
    bpe_cls = _discover_class(helion.data, "BpeTrainer")
    comp_cls = _discover_class(helion.evaluation, "TokenizerComparison")
    orig_train = bpe_cls.train
    orig_run = comp_cls.run
    seen_train: set[str] = set()
    captured_eval: set[str] = set()

    def _spy_train(self: Any, texts: Any, *args: Any, **kwargs: Any) -> Any:
        items = list(texts)
        seen_train.update(items)
        return orig_train(self, items, *args, **kwargs)

    def _spy_run(self: Any, *args: Any, **kwargs: Any) -> Any:
        bound = inspect.signature(orig_run).bind(self, *args, **kwargs)
        bound.apply_defaults()
        for source in (bound.arguments, vars(self)):
            for key, val in source.items():
                if "held_out" in key and isinstance(val, dict):
                    for group in val.values():
                        captured_eval.update(group)
        return orig_run(self, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(bpe_cls, "train", _spy_train)
        mp.setattr(comp_cls, "run", _spy_run)
        assert main(["study", "--config", str(cfg_path)]) == 0

    assert len(seen_train) > 0 and len(captured_eval) > 0
    assert seen_train.isdisjoint(captured_eval)
    return json.loads((out_dir / "report.json").read_text(encoding="utf-8"))


def test_cli_tokenizer_help_and_error_handling(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Requirement: M4 cli.tokenizer — lists subcommands and rejects invalid args/files."""
    with pytest.raises(SystemExit) as exc_info:
        main(["--help"])
    assert exc_info.value.code == 0
    help_out = capsys.readouterr().out
    for subcommand in ("train", "study", "pack"):
        assert subcommand in help_out

    with pytest.raises(SystemExit) as bad_cmd:
        main(["invalid_workflow"])
    assert bad_cmd.value.code != 0

    try:
        rc = main(["study", "--config", str(tmp_path / "missing.yaml")])
        assert rc != 0
    except (FileNotFoundError, NodeError, SystemExit) as exc:
        if isinstance(exc, SystemExit):
            assert exc.code != 0


def test_cli_tokenizer_study_datasets_no_leakage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Requirement: §4 & M4 cli.tokenizer — datasets study has bpt > 0 and zero leakage."""
    domain_paths = _write_local_domain_files(tmp_path)
    out_dir = tmp_path / "study_datasets_out"
    cfg_path = tmp_path / "stage1_datasets.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "tokenizer_type": "bpe",
                "vocab_sizes": [544, 608],
                "seed": 42,
                "held_out_fraction": 0.25,
                "datasets": domain_paths,
                "output_dir": str(out_dir),
            }
        ),
        encoding="utf-8",
    )
    report = _run_study_with_leakage_spy(cfg_path, out_dir, monkeypatch)
    assert len(report["results"]) == 2
    for item in report["results"]:
        assert item["bytes_per_token"] > 0.0
        for dom in ("english", "code", "math"):
            assert item["bytes_per_token_by_domain"][dom] > 0.0


def test_cli_tokenizer_study_texts_no_leakage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Requirement: §4 & M4 cli.tokenizer — texts study omits held_out without leakage."""
    out_dir = tmp_path / "study_texts_out"
    cfg_path = tmp_path / "stage1_texts.yaml"
    unique_texts = [f"Standalone study document #{idx} with rich tokens." for idx in range(16)]
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "tokenizer_type": "bpe",
                "vocab_sizes": [544],
                "seed": 42,
                "held_out_fraction": 0.25,
                "texts": unique_texts,
                "output_dir": str(out_dir),
            }
        ),
        encoding="utf-8",
    )
    report = _run_study_with_leakage_spy(cfg_path, out_dir, monkeypatch)
    assert report["results"][0]["bytes_per_token"] > 0.0
