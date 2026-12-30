"""Unit tests for the helion-depth-distill CLI entry point."""

from pathlib import Path

from helion.cli.depth_distill import _build_parser, main


def test_build_parser_parses_config_and_optional_max_steps() -> None:
    """_build_parser parses --config, --max-steps, --resume, and --init-from."""
    parser = _build_parser()

    args_default = parser.parse_args(["--config", "cfg.yaml"])
    assert args_default.config == "cfg.yaml"
    assert args_default.max_steps is None
    assert args_default.resume is None
    assert args_default.init_from is None

    args_override = parser.parse_args([
        "--config", "cfg.yaml",
        "--max-steps", "5",
        "--resume", "latest.pt",
        "--init-from", "pretrain.pt",
    ])
    assert args_override.config == "cfg.yaml"
    assert args_override.max_steps == 5
    assert args_override.resume == "latest.pt"
    assert args_override.init_from == "pretrain.pt"


def test_main_missing_config_exits_nonzero_via_exception_handler(tmp_path: Path) -> None:
    """main returns a non-zero exit code cleanly when --config points to a missing file."""
    missing = str(tmp_path / "does_not_exist.yaml")
    exit_code = main(["--config", missing])
    assert exit_code != 0


def test_cli_resume_clears_yaml_init_from(tmp_path: Path, monkeypatch: object) -> None:
    """CLI --resume overrides init_from in YAML without raising mutual-exclusion error."""
    import helion.cli.depth_distill as cli_mod

    cfg_path = tmp_path / "dd.yaml"
    cfg_path.write_text(
        "model_config: configs/models/helion_7b/dense_looped_k1_8.yaml\n"
        "init_from: pretrained.pt\n"
        "train_cache_dir: data/cache/tokens/missing\n",
        encoding="utf-8",
    )
    captured: dict[str, object] = {}

    class _FakeTrainer:
        def __init__(self, cfg: object, model: object, loader: object) -> None:
            del model, loader
            captured["cfg"] = cfg

        def train(self) -> dict[str, object]:
            return {"final_step": 0}

    mp = monkeypatch  # type: ignore[assignment]
    mp.setattr(cli_mod, "_load_model_from_yaml", lambda _p: object())  # type: ignore[attr-defined]
    mp.setattr(cli_mod, "PackedTokenDataset", lambda _p: object())  # type: ignore[attr-defined]
    mp.setattr(cli_mod, "PretrainLoader", lambda *a, **k: object())  # type: ignore[attr-defined]
    mp.setattr(cli_mod, "DepthDistillTrainer", _FakeTrainer)  # type: ignore[attr-defined]

    assert main(["--config", str(cfg_path), "--resume", "latest.pt"]) == 0
    cfg_out = captured["cfg"]
    assert cfg_out.resume_from == "latest.pt"  # type: ignore[attr-defined]
    assert cfg_out.init_from is None  # type: ignore[attr-defined]
