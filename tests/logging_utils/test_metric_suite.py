"""Unit tests for config-driven MetricSuite (docs/specs/llm_pretrain.md §5 M4)."""

import math
from pathlib import Path

import pytest

import helion.metrics.diagnostics  # noqa: F401
import helion.metrics.performance  # noqa: F401
import helion.metrics.quality  # noqa: F401
from helion.core.errors.config_schema_error import ConfigSchemaError
from helion.core.errors.unknown_type_error import UnknownTypeError
from helion.logging_utils.metric_suite import MetricSuite


def test_metric_suite_loads_production_pretrain_yaml() -> None:
    """Requirement: M4 MetricSuite — loads configs/metrics/pretrain.yaml cleanly."""
    suite = MetricSuite.from_yaml("configs/metrics/pretrain.yaml")
    try:
        suite.update({"loss": 2.0, "num_tokens": 16, "num_bytes": 32, "grad_norm": 1.0})
        # every_n_steps is 10 in pretrain.yaml: step 1 emits nothing, step 10 emits scalars.
        console_s1, tb_s1 = suite.collect(step=1)
        assert console_s1 == {}
        assert tb_s1 == {}

        console_s10, tb_s10 = suite.collect(step=10)
        assert "bits_per_byte" in console_s10
        assert "train/loss_total" in console_s10
        assert "perplexity" in console_s10
        assert "perplexity" in tb_s10
        assert "optim/clip_fraction" in tb_s10
    finally:
        suite.close()


def test_metric_suite_console_vs_tensorboard_routing_and_window_reset() -> None:
    """Requirement: M4 MetricSuite — routes console vs TB and preserves cumulative metrics."""
    suite = MetricSuite(
        [
            {
                "type": "perplexity",
                "log_console": True,
                "log_tensorboard": False,
                "every_n_steps": 2,
            },
            {
                "type": "tokens_seen",
                "log_console": False,
                "log_tensorboard": True,
                "every_n_steps": 2,
            },
        ]
    )
    try:
        suite.update({"loss": 1.0, "num_tokens": 10})
        assert suite.collect(step=1) == ({}, {})

        suite.update({"loss": 3.0, "num_tokens": 10})
        console_s2, tb_s2 = suite.collect(step=2)
        assert console_s2["perplexity"] == pytest.approx(math.exp(2.0), rel=1e-6)
        assert "tokens_seen" not in console_s2
        assert "perplexity" not in tb_s2
        assert tb_s2["tokens_seen"] == pytest.approx(20.0, abs=1e-6)

        # Step 3-4: perplexity window reset after step 2, whereas tokens_seen stays cumulative!
        suite.update({"loss": 0.5, "num_tokens": 5})
        suite.update({"loss": 0.5, "num_tokens": 5})
        console_s4, tb_s4 = suite.collect(step=4)
        assert console_s4["perplexity"] == pytest.approx(math.exp(0.5), rel=1e-6)
        assert tb_s4["tokens_seen"] == pytest.approx(30.0, abs=1e-6)
    finally:
        suite.close()


def test_metric_suite_rejects_unknown_type_and_bad_schema(tmp_path: Path) -> None:
    """Requirement: M4 MetricSuite — raises UnknownTypeError and ConfigSchemaError."""
    with pytest.raises(UnknownTypeError):
        MetricSuite([{"type": "fp8_quant_error", "log_console": True, "log_tensorboard": True}])

    with pytest.raises(ConfigSchemaError):
        MetricSuite([{"log_console": True, "log_tensorboard": True}])

    bad_yaml = tmp_path / "bad_metrics.yaml"
    bad_yaml.write_text("metrics: not_a_list\n", encoding="utf-8")
    with pytest.raises(ConfigSchemaError):
        MetricSuite.from_yaml(bad_yaml)
