"""Unit tests for DepthDistillConfig."""

from pathlib import Path

import pytest
import torch
import yaml
from pydantic import ValidationError

from helion.core.nodes.graph_module import GraphModule
from helion.core.nodes.sequential_model_expander import SequentialModelExpander
from helion.training.engine.depth_distill_config import DepthDistillConfig


def test_depth_distill_config_defaults() -> None:
    """Default values are valid and match expected baseline hyperparameters."""
    cfg = DepthDistillConfig()
    assert cfg.student_loops == 1
    assert cfg.teacher_loops == 4
    assert cfg.temperature == 1.0
    assert cfg.distill_weight == 1.0
    assert cfg.ce_weight == 0.0
    assert cfg.pure_bf16 is False
    assert cfg.use_gradient_checkpointing is False
    assert cfg.checkpoint_every_n_layers == 1
    assert cfg.save_every_steps == 500
    assert cfg.auto_resume is False
    assert cfg.resume_from is None
    assert cfg.torch_titan_fp8.enabled is False


def test_depth_distill_config_teacher_less_than_student_raises() -> None:
    """Setting teacher_loops < student_loops raises a Pydantic ValidationError."""
    with pytest.raises(ValidationError, match="teacher_loops"):
        DepthDistillConfig(student_loops=3, teacher_loops=2)


def test_depth_distill_config_rejects_invalid_resume_and_pure_bf16() -> None:
    """Rejects simultaneous init_from + resume_from and pure_bf16 without bf16."""
    with pytest.raises(ValidationError, match="mutually exclusive"):
        DepthDistillConfig(init_from="a.pt", resume_from="b.pt")
    with pytest.raises(ValidationError, match="pure_bf16"):
        DepthDistillConfig(pure_bf16=True, precision="fp32")


def test_depth_distill_config_from_yaml() -> None:
    """All shipped depth_distill YAML configs validate and 7B targets dense_looped_k1_8."""
    paths = sorted(Path("configs/training/depth_distill").glob("*.yaml"))
    assert len(paths) >= 6
    for path in paths:
        cfg = DepthDistillConfig.from_yaml(path)
        assert cfg.teacher_loops >= cfg.student_loops, str(path)
        assert cfg.temperature > 0.0, str(path)
        assert cfg.model_config_path is not None, str(path)

    cfg_7b = DepthDistillConfig.from_yaml("configs/training/depth_distill/helion_7b_elr.yaml")
    assert cfg_7b.model_config_path == "configs/models/helion_7b/dense_looped_k1_8.yaml"
    assert cfg_7b.seq_len == 8192
    assert cfg_7b.optimizer is not None and cfg_7b.optimizer["type"] == "adamw_8bit"
    assert cfg_7b.schedule is not None and cfg_7b.schedule["type"] == "warmup_cosine"
    assert cfg_7b.use_gradient_checkpointing is True
    assert cfg_7b.checkpoint_every_n_layers == 4
    assert cfg_7b.torch_titan_fp8.enabled is True
    assert cfg_7b.save_every_steps == 250
    assert cfg_7b.auto_resume is True

    raw = yaml.safe_load(Path(cfg_7b.model_config_path).read_text(encoding="utf-8"))
    _, spec, blocks = SequentialModelExpander().expand(raw)
    with torch.device("meta"):
        model = GraphModule(spec, level="model", block_defs=blocks)
    assert model is not None
