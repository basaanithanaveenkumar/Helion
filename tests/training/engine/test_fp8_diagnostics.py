"""Unit tests for ``Fp8Diagnostics``."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import pytest
import torch
import torch.nn as nn
from loguru import logger

from helion.training.engine.fp8_diagnostics import Fp8Diagnostics
from helion.training.engine.torch_titan_fp8_config import TorchTitanFp8Config


class Float8Linear(nn.Linear):
    """Fake ``Float8Linear`` subclass for testing without torchao."""


class _ToyModel(nn.Module):
    def __init__(self, *, use_fp8: bool = True, bad_skip: bool = False) -> None:
        super().__init__()
        lin_cls = Float8Linear if use_fp8 else nn.Linear
        self.proj = lin_cls(4, 4, bias=False)
        self.lm_head = nn.Linear(4, 4, bias=False)
        self.adaptive_delta = Float8Linear(4, 4, bias=False) if bad_skip else nn.Linear(4, 4)


@contextmanager
def _capture_logs() -> Iterator[list[tuple[str, str]]]:
    records: list[tuple[str, str]] = []
    sink_id = logger.add(
        lambda msg: records.append((msg.record["level"].name, msg.record["message"])),
        level="DEBUG",
    )
    try:
        yield records
    finally:
        logger.remove(sink_id)


def test_startup_audit_counts_valid_conversion_and_dtypes() -> None:
    model = _ToyModel(use_fp8=True, bad_skip=False)
    cfg = TorchTitanFp8Config(enabled=True, debug_steps=5)
    diag = Fp8Diagnostics(model, cfg, torch.device("cpu"))

    with _capture_logs() as logs:
        audit = diag.log_startup_audit()

    assert audit["fp8_linear_count"] == 1
    assert audit["kept_linear_count"] == 2
    assert audit["weight_dtypes"].get("float32", 0) >= 3
    assert audit["bad_skipped_converted"] == []
    assert any(lvl == "INFO" and "[FP8 Audit]" in msg for lvl, msg in logs)
    assert not any(lvl == "ERROR" for lvl, _ in logs)


def test_startup_audit_errors_on_zero_fp8_and_bad_skipped_module() -> None:
    plain_model = _ToyModel(use_fp8=False, bad_skip=False)
    cfg = TorchTitanFp8Config(enabled=True, debug_steps=5)
    diag_plain = Fp8Diagnostics(plain_model, cfg, torch.device("cpu"))

    with _capture_logs() as logs_plain:
        audit_plain = diag_plain.log_startup_audit()

    assert audit_plain["fp8_linear_count"] == 0
    assert any(lvl == "ERROR" and "0 Float8Linear" in msg for lvl, msg in logs_plain)

    bad_model = _ToyModel(use_fp8=True, bad_skip=True)
    diag_bad = Fp8Diagnostics(bad_model, cfg, torch.device("cpu"))

    with _capture_logs() as logs_bad:
        audit_bad = diag_bad.log_startup_audit()

    assert "adaptive_delta" in audit_bad["bad_skipped_converted"]
    assert any(lvl == "ERROR" and "converted to FP8" in msg for lvl, msg in logs_bad)


def test_is_active_window_and_zero_debug_steps() -> None:
    model = _ToyModel()
    cfg = TorchTitanFp8Config(enabled=True, debug_steps=3)
    diag = Fp8Diagnostics(model, cfg, torch.device("cpu"), start_step=10)

    assert diag.is_active(10) is False
    assert diag.is_active(11) is True
    assert diag.is_active(12) is True
    assert diag.is_active(13) is True
    assert diag.is_active(14) is False

    off_diag = Fp8Diagnostics(
        model, TorchTitanFp8Config(enabled=True, debug_steps=0), torch.device("cpu"), start_step=0
    )
    assert off_diag.is_active(0) is False
    assert off_diag.is_active(1) is False


def test_inspect_step_inactive_active_scalars_and_final_summary() -> None:
    model = _ToyModel()
    with torch.no_grad():
        model.proj.weight.fill_(1.5)
        model.proj.weight.grad = torch.full_like(model.proj.weight, 0.25)
        model.adaptive_delta.weight.grad = torch.full_like(model.adaptive_delta.weight, 0.1)

    cfg = TorchTitanFp8Config(enabled=True, debug_steps=2)
    diag = Fp8Diagnostics(model, cfg, torch.device("cpu"), start_step=5)
    batch_out = {"grad_norm": 1.0, "weight_norm": 2.0, "tokens_per_second": 500.0, "z_loss": 0.01}

    assert diag.inspect_step(5, 2.0, batch_out, grad_clip_norm=1.0) == {}
    assert diag.inspect_step(8, 2.0, batch_out, grad_clip_norm=1.0) == {}

    with _capture_logs() as logs:
        s6 = diag.inspect_step(6, 2.0, batch_out, grad_clip_norm=1.0)
        assert not any("[FP8 Diagnostics]" in msg for _, msg in logs)
        s7 = diag.inspect_step(7, 1.8, batch_out, grad_clip_norm=1.0)

    for key in (
        "fp8_debug/fp8_max_abs_w",
        "fp8_debug/fp8_max_abs_g",
        "fp8_debug/fp8_zero_grad_frac",
        "fp8_debug/elr_max_abs_w",
        "fp8_debug/elr_max_abs_g",
        "fp8_debug/grad_to_weight_ratio",
    ):
        assert key in s6 and key in s7

    assert s6["fp8_debug/fp8_max_abs_w"] == pytest.approx(1.5)
    assert s6["fp8_debug/fp8_max_abs_g"] == pytest.approx(0.25)
    assert s6["fp8_debug/grad_to_weight_ratio"] == pytest.approx(0.5)
    assert any(lvl == "INFO" and "[FP8 Diagnostics] PASSED" in msg for lvl, msg in logs)


def test_inspect_step_warnings_for_high_loss_weight_dead_grad_and_non_finite() -> None:
    model = _ToyModel()
    cfg = TorchTitanFp8Config(enabled=True, debug_steps=5, fail_on_non_finite=False)
    diag = Fp8Diagnostics(model, cfg, torch.device("cpu"), start_step=0)
    batch_out = {"grad_norm": 0.5, "weight_norm": 1.0}

    with torch.no_grad():
        model.proj.weight.fill_(250.0)
        model.proj.weight.grad = torch.zeros_like(model.proj.weight)

    with _capture_logs() as logs:
        diag.inspect_step(2, 25.0, batch_out, grad_clip_norm=1.0)
        diag.inspect_step(3, float("nan"), batch_out, grad_clip_norm=1.0)
        model.proj.weight.grad = torch.full_like(model.proj.weight, float("inf"))
        diag.inspect_step(4, 2.0, batch_out, grad_clip_norm=1.0)

    warn_msgs = [msg for lvl, msg in logs if lvl == "WARNING"]
    err_msgs = [msg for lvl, msg in logs if lvl == "ERROR"]
    assert any("high loss=" in m for m in warn_msgs)
    assert any("fp8_max_abs_w=" in m for m in warn_msgs)
    assert any("fp8_zero_grad_frac=" in m for m in warn_msgs)
    assert sum("non-finite (" in m for m in err_msgs) == 2


def test_inspect_step_raises_when_fail_on_non_finite_enabled() -> None:
    model = _ToyModel()
    cfg = TorchTitanFp8Config(enabled=True, debug_steps=3, fail_on_non_finite=True)
    diag = Fp8Diagnostics(model, cfg, torch.device("cpu"), start_step=0)
    batch_out = {"grad_norm": 1.0, "weight_norm": 1.0}

    with pytest.raises(RuntimeError, match="fail_on_non_finite"):
        diag.inspect_step(1, float("nan"), batch_out, grad_clip_norm=1.0)

    model.proj.weight.grad = torch.full_like(model.proj.weight, float("inf"))
    with pytest.raises(RuntimeError, match="fail_on_non_finite"):
        diag.inspect_step(2, 1.0, batch_out, grad_clip_norm=1.0)


def test_inspect_step_tok_per_s_fallback_and_lr_logging() -> None:
    """Derives tok/s from num_tokens/step_time_seconds and logs optimizer or batch_out LRs."""
    model = _ToyModel()
    with torch.no_grad():
        model.proj.weight.fill_(1.0)
        model.proj.weight.grad = torch.full_like(model.proj.weight, 0.1)

    cfg = TorchTitanFp8Config(enabled=True, debug_steps=5)
    opt = torch.optim.SGD(
        [
            {"params": [model.proj.weight], "lr": 1.5e-2, "use_muon": True},
            {"params": [model.lm_head.weight], "lr": 3.0e-4, "use_muon": False},
        ]
    )
    diag_with_opt = Fp8Diagnostics(model, cfg, torch.device("cpu"), start_step=0, optimizer=opt)
    batch_out = {
        "grad_norm": 1.0,
        "weight_norm": 2.0,
        "num_tokens": 10000,
        "step_time_seconds": 0.5,
        "lr": 9.9e-3,
    }
    with _capture_logs() as logs_opt:
        diag_with_opt.inspect_step(1, 2.0, batch_out, grad_clip_norm=1.0)

    info_opt = [msg for lvl, msg in logs_opt if lvl == "INFO" and "[FP8 Debug " in msg]
    assert len(info_opt) == 1
    assert "tok/s=20000" in info_opt[0]
    assert "lr=1.50e-02/3.00e-04" in info_opt[0]

    diag_no_opt = Fp8Diagnostics(model, cfg, torch.device("cpu"), start_step=0, optimizer=None)
    with _capture_logs() as logs_no_opt:
        diag_no_opt.inspect_step(1, 2.0, batch_out, grad_clip_norm=1.0)

    info_no_opt = [msg for lvl, msg in logs_no_opt if lvl == "INFO" and "[FP8 Debug " in msg]
    assert len(info_no_opt) == 1
    assert "tok/s=20000" in info_no_opt[0]
    assert "lr=9.90e-03" in info_no_opt[0]


def test_inspect_step_logs_sample_dead_layer_names_for_none_and_zero_grads() -> None:
    """Dead-layer warning includes sample=[...] for both None grads and all-zero grads."""
    model = _ToyModel()
    cfg = TorchTitanFp8Config(enabled=True, debug_steps=5, fail_on_non_finite=False)
    diag = Fp8Diagnostics(model, cfg, torch.device("cpu"), start_step=0)
    batch_out = {"grad_norm": 0.5, "weight_norm": 1.0}

    model.proj.weight.grad = None
    with _capture_logs() as logs_none:
        diag.inspect_step(2, 2.0, batch_out, grad_clip_norm=1.0)
    warn_none = [msg for lvl, msg in logs_none if lvl == "WARNING"]
    assert any("fp8_zero_grad_frac=" in m and "sample=['proj']" in m for m in warn_none)

    model.proj.weight.grad = torch.zeros_like(model.proj.weight)
    with _capture_logs() as logs_zero:
        diag.inspect_step(3, 2.0, batch_out, grad_clip_norm=1.0)
    warn_zero = [msg for lvl, msg in logs_zero if lvl == "WARNING"]
    assert any("fp8_zero_grad_frac=" in m and "sample=['proj']" in m for m in warn_zero)


def test_inspect_step_logs_data_wait_seconds_default_and_explicit() -> None:
    """[FP8 Debug] INFO line includes wait=0.00s by default and explicit data_wait_seconds."""
    model = _ToyModel()
    with torch.no_grad():
        model.proj.weight.fill_(1.0)
        model.proj.weight.grad = torch.full_like(model.proj.weight, 0.1)

    cfg = TorchTitanFp8Config(enabled=True, debug_steps=5)
    diag = Fp8Diagnostics(model, cfg, torch.device("cpu"), start_step=0)

    with _capture_logs() as logs_default:
        diag.inspect_step(1, 2.0, {"grad_norm": 1.0, "weight_norm": 2.0}, grad_clip_norm=1.0)
    info_default = [msg for lvl, msg in logs_default if lvl == "INFO" and "[FP8 Debug " in msg]
    assert len(info_default) == 1
    assert "wait=0.00s" in info_default[0]

    with _capture_logs() as logs_explicit:
        diag.inspect_step(
            2,
            2.0,
            {"grad_norm": 1.0, "weight_norm": 2.0, "data_wait_seconds": 1.25},
            grad_clip_norm=1.0,
        )
    info_explicit = [msg for lvl, msg in logs_explicit if lvl == "INFO" and "[FP8 Debug " in msg]
    assert len(info_explicit) == 1
    assert "wait=1.25s" in info_explicit[0]


class MXLinear(nn.Linear):
    """Fake ``MXLinear`` subclass for testing MXFP8 diagnostics without torchao."""


class _ToyMxModel(nn.Module):
    def __init__(self, *, bad_skip: bool = False) -> None:
        super().__init__()
        self.proj = MXLinear(4, 4, bias=False)
        self.lm_head = nn.Linear(4, 4, bias=False)
        self.adaptive_delta = MXLinear(4, 4, bias=False) if bad_skip else nn.Linear(4, 4)


def test_mx_linear_recognized_in_startup_audit_and_inspect_step() -> None:
    """MXLinear is counted, skip-checked, and tracked identically to Float8Linear."""
    model = _ToyMxModel(bad_skip=False)
    with torch.no_grad():
        model.proj.weight.fill_(1.5)
        model.proj.weight.grad = torch.full_like(model.proj.weight, 0.25)
        model.adaptive_delta.weight.grad = torch.full_like(model.adaptive_delta.weight, 0.1)

    cfg = TorchTitanFp8Config(enabled=True, debug_steps=2)
    diag = Fp8Diagnostics(model, cfg, torch.device("cpu"), start_step=0)

    with _capture_logs() as logs:
        audit = diag.log_startup_audit()
    assert audit["fp8_linear_count"] == 1
    assert audit["kept_linear_count"] == 2
    assert audit["bad_skipped_converted"] == []
    assert not any(lvl == "ERROR" for lvl, _ in logs)

    scalars = diag.inspect_step(
        1, 2.0, {"grad_norm": 1.0, "weight_norm": 2.0}, grad_clip_norm=1.0
    )
    assert scalars["fp8_debug/fp8_max_abs_w"] == pytest.approx(1.5)
    assert scalars["fp8_debug/fp8_max_abs_g"] == pytest.approx(0.25)
    assert scalars["fp8_debug/fp8_zero_grad_frac"] == pytest.approx(0.0)

    bad_model = _ToyMxModel(bad_skip=True)
    bad_diag = Fp8Diagnostics(bad_model, cfg, torch.device("cpu"), start_step=0)
    with _capture_logs() as bad_logs:
        bad_audit = bad_diag.log_startup_audit()
    assert "adaptive_delta" in bad_audit["bad_skipped_converted"]
    assert any(lvl == "ERROR" and "converted to FP8" in msg for lvl, msg in bad_logs)


def test_watch_step_noop_within_debug_window() -> None:
    model = _ToyModel()
    cfg = TorchTitanFp8Config(enabled=True, debug_steps=5, watchdog_weight_interval=1)
    diag = Fp8Diagnostics(model, cfg, torch.device("cpu"), start_step=10)
    batch_out = {"grad_norm": 1.0, "skipped_step": 1.0, "skipped_steps_total": 1.0}

    assert diag.watch_step(10, float("nan"), batch_out, grad_clip_norm=1.0) == {}
    assert diag.watch_step(15, float("nan"), batch_out, grad_clip_norm=1.0) == {}


def test_watch_step_errors_warnings_and_skips_weight_scan_off_interval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _ToyModel()
    cfg = TorchTitanFp8Config(
        enabled=True, debug_steps=2, watchdog_weight_interval=10, fail_on_non_finite=False
    )
    diag = Fp8Diagnostics(model, cfg, torch.device("cpu"), start_step=0)

    measure_calls = 0
    orig_measure = diag._measure_group

    def _spy_measure(*args, **kwargs):  # type: ignore[no-untyped-def]
        nonlocal measure_calls
        measure_calls += 1
        return orig_measure(*args, **kwargs)

    monkeypatch.setattr(diag, "_measure_group", _spy_measure)

    with _capture_logs() as logs:
        s3 = diag.watch_step(
            3, 2.0, {"grad_norm": 1.0, "skipped_step": 1.0, "skipped_steps_total": 1.0}, 1.0
        )
        diag.watch_step(4, float("nan"), {"grad_norm": 1.0, "skipped_steps_total": 1.0}, 1.0)
        diag.watch_step(5, 2.0, {"grad_norm": float("inf"), "skipped_steps_total": 1.0}, 1.0)
        diag.watch_step(6, 25.0, {"grad_norm": 30.0, "skipped_steps_total": 1.0}, 1.0)

    assert measure_calls == 0
    assert s3["fp8_watchdog/skipped_steps_total"] == pytest.approx(1.0)
    err_msgs = [msg for lvl, msg in logs if lvl == "ERROR"]
    warn_msgs = [msg for lvl, msg in logs if lvl == "WARNING"]
    assert len(err_msgs) >= 3
    assert len(warn_msgs) >= 2


def test_watch_step_scans_weights_on_interval_and_warns_or_errors() -> None:
    model = _ToyModel()
    cfg = TorchTitanFp8Config(
        enabled=True, debug_steps=2, watchdog_weight_interval=5, fail_on_non_finite=False
    )
    diag = Fp8Diagnostics(model, cfg, torch.device("cpu"), start_step=0)

    with torch.no_grad():
        model.proj.weight.fill_(1.5)
    with _capture_logs() as logs_ok:
        s5 = diag.watch_step(5, 2.0, {"grad_norm": 1.0, "skipped_steps_total": 0.0}, 1.0)
    assert s5["fp8_watchdog/fp8_max_abs_w"] == pytest.approx(1.5)
    assert s5["fp8_watchdog/skipped_steps_total"] == pytest.approx(0.0)
    assert not any(lvl in ("WARNING", "ERROR") for lvl, _ in logs_ok)

    with torch.no_grad():
        model.proj.weight.fill_(250.0)
    with _capture_logs() as logs_warn:
        s10 = diag.watch_step(10, 2.0, {"grad_norm": 1.0, "skipped_steps_total": 0.0}, 1.0)
    assert s10["fp8_watchdog/fp8_max_abs_w"] == pytest.approx(250.0)
    assert any(lvl == "WARNING" for lvl, _ in logs_warn)

    with torch.no_grad():
        model.proj.weight.fill_(float("nan"))
    with _capture_logs() as logs_err:
        diag.watch_step(15, 2.0, {"grad_norm": 1.0, "skipped_steps_total": 0.0}, 1.0)
    assert any(lvl == "ERROR" for lvl, _ in logs_err)


def test_watch_step_raises_when_fail_on_non_finite_enabled() -> None:
    model = _ToyModel()
    cfg = TorchTitanFp8Config(
        enabled=True, debug_steps=2, watchdog_weight_interval=5, fail_on_non_finite=True
    )
    diag = Fp8Diagnostics(model, cfg, torch.device("cpu"), start_step=0)

    with pytest.raises(RuntimeError):
        diag.watch_step(3, float("nan"), {"grad_norm": 1.0}, 1.0)

    with pytest.raises(RuntimeError):
        diag.watch_step(4, 2.0, {"grad_norm": float("inf")}, 1.0)

    with torch.no_grad():
        model.proj.weight.fill_(float("nan"))
    with pytest.raises(RuntimeError):
        diag.watch_step(5, 2.0, {"grad_norm": 1.0}, 1.0)


def test_inspect_step_handles_zeroed_grads_on_skipped_non_finite_grad_norm() -> None:
    """inspect_step raises on non-finite grad_norm and suppresses spurious dead-layer warnings."""
    model = _ToyModel()
    model.proj.weight.grad = None
    batch_out = {"grad_norm": float("nan"), "weight_norm": 1.0, "skipped_step": 1.0}

    diag_warn = Fp8Diagnostics(
        model,
        TorchTitanFp8Config(enabled=True, debug_steps=5, fail_on_non_finite=False),
        torch.device("cpu"),
    )
    with _capture_logs() as logs:
        diag_warn.inspect_step(2, 2.0, batch_out, grad_clip_norm=1.0)
    assert any(lvl == "ERROR" and "non-finite" in msg for lvl, msg in logs)
    assert not any("fp8_zero_grad_frac=" in msg for _, msg in logs)

    diag_fail = Fp8Diagnostics(
        model,
        TorchTitanFp8Config(enabled=True, debug_steps=5, fail_on_non_finite=True),
        torch.device("cpu"),
    )
    with pytest.raises(RuntimeError, match="fail_on_non_finite"):
        diag_fail.inspect_step(2, 2.0, batch_out, grad_clip_norm=1.0)
