"""Unit tests for Section 9.2/9.6 PortValidator static/runtime checks and hook invariance."""

from typing import Any

import pytest
import torch
import torch.nn as nn
from torch import Tensor

from helion.core.errors.dtype_mismatch_error import DTypeMismatchError
from helion.core.errors.missing_input_error import MissingInputError
from helion.core.errors.output_contract_error import OutputContractError
from helion.core.errors.shape_mismatch_error import ShapeMismatchError
from helion.core.ports.port_spec import PortSpec
from helion.core.ports.port_validator import PortValidator

_TOY_IN_PORTS = (
    PortSpec("tokens", ("B", "T", "D"), "floating"),
    PortSpec("mask", ("B", "T"), "bool", optional=True),
)
_TOY_OUT_PORTS = (PortSpec("output", ("B", "T", 4), "floating"),)


class _StochasticProj(nn.Module):
    """Toy module consuming RNG in forward to verify zero-RNG-drift hook invariance."""

    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(8, 4)

    def forward(self, tokens: Tensor, mask: Tensor | None = None) -> Tensor:
        out = self.proj(tokens)
        jitter = torch.randn_like(out) * 0.05
        if mask is not None:
            out = out * mask.unsqueeze(-1).to(out.dtype)
        return out + jitter


class _BadOutputModule(nn.Module):
    """Module returning configurable invalid output structures to test post-hook checks."""

    def __init__(self, payload: Any) -> None:
        super().__init__()
        self.payload = payload

    def forward(self, tokens: Tensor) -> Any:
        return self.payload


def _seeded_run(
    mod: nn.Module, base_x: Tensor, mask: Tensor, seed: int = 101
) -> tuple[Tensor, Tensor, Tensor]:
    """Execute forward + backward under fixed seed and capture output, input grad, and RNG."""
    torch.manual_seed(seed)
    x = base_x.clone().requires_grad_(True)
    y = mod(x, mask=mask)
    y.sum().backward()
    assert x.grad is not None
    return y, x.grad, torch.get_rng_state()


def test_check_tensor_dtype_families_symbols_and_ellipsis() -> None:
    """Requirement: §9.2 PortValidator — checks floating/int64/bool, symbols, fixed, ellipsis."""
    flt_spec = PortSpec("x", ("B", "T", "D"), "floating")
    for dt in (torch.float32, torch.bfloat16, torch.float16):
        bindings: dict[str, int] = {}
        PortValidator.check_tensor(torch.zeros(2, 3, 8, dtype=dt), flt_spec, bindings, "n.a")
        assert bindings == {"B": 2, "T": 3, "D": 8}

    PortValidator.check_tensor(
        torch.ones(2, 3, dtype=torch.int64), PortSpec("ids", ("B", 3), "int64"), {}, "n.ids"
    )
    ell = PortSpec("m", ("...", 4), "bool")
    PortValidator.check_tensor(torch.ones(4, dtype=torch.bool), ell, {}, "n.m")
    PortValidator.check_tensor(torch.ones(2, 5, 4, dtype=torch.bool), ell, {}, "n.m")

    with pytest.raises(DTypeMismatchError, match=r"n\.ids"):
        PortValidator.check_tensor(
            torch.ones(2, 3, dtype=torch.int32), PortSpec("ids", ("B", 3), "int64"), {}, "n.ids"
        )
    with pytest.raises(ShapeMismatchError, match=r"n\.a"):
        PortValidator.check_tensor(torch.zeros(2, 3, 16), flt_spec, {"D": 8}, "n.a")
    with pytest.raises(ShapeMismatchError, match=r"n\.m"):
        PortValidator.check_tensor(torch.tensor(True), ell, {}, "n.m")


def test_map_outputs_tensor_dict_tuple_and_contract_errors() -> None:
    """Requirement: §9.2 PortValidator.map_outputs — maps Tensor/dict/tuple and rejects invalid."""
    p_a = PortSpec("a", ("B",), "floating")
    p_b_opt = PortSpec("b", ("B",), "floating", optional=True)
    p_b_req = PortSpec("b", ("B",), "floating")
    t = torch.ones(2)

    assert PortValidator.map_outputs(t, (p_a,), "node.single") == {"a": t}
    assert PortValidator.map_outputs({"a": t}, (p_a, p_b_opt), "node.dict") == {"a": t}
    assert PortValidator.map_outputs((t, t), (p_a, p_b_req), "node.tup") == {"a": t, "b": t}

    with pytest.raises(OutputContractError, match=r"node\.single"):
        PortValidator.map_outputs(t, (p_a, p_b_req), "node.single")
    with pytest.raises(OutputContractError, match=r"node\.dict"):
        PortValidator.map_outputs({"a": t}, (p_a, p_b_req), "node.dict")
    with pytest.raises(OutputContractError, match=r"node\.dict"):
        PortValidator.map_outputs({"a": t, "extra": t}, (p_a,), "node.dict")
    with pytest.raises(OutputContractError, match=r"node\.tup"):
        PortValidator.map_outputs((t,), (p_a, p_b_req), "node.tup")
    with pytest.raises(OutputContractError, match=r"node\.bad"):
        PortValidator.map_outputs([t], (p_a,), "node.bad")


def test_forward_hooks_preserve_outputs_grads_rng_and_state_dict() -> None:
    """Requirement: §9.6 — hooks leave outputs, gradients, RNG state, and state_dict identical."""
    torch.manual_seed(77)
    plain, hooked = _StochasticProj(), _StochasticProj()
    hooked.load_state_dict(plain.state_dict())
    PortValidator.attach_hooks(hooked, _TOY_IN_PORTS, _TOY_OUT_PORTS, "toy.proj", {"D": 8})

    assert list(hooked.state_dict().keys()) == list(plain.state_dict().keys())
    for key, val in plain.state_dict().items():
        assert torch.equal(hooked.state_dict()[key], val)

    base_x = torch.randn(2, 5, 8)
    mask = torch.tensor([[True, True, False, True, False], [True, False, True, True, True]])
    y_plain, gx_plain, rng_plain = _seeded_run(plain, base_x, mask)
    y_hooked, gx_hooked, rng_hooked = _seeded_run(hooked, base_x, mask)

    assert torch.equal(y_hooked, y_plain)
    assert torch.equal(gx_hooked, gx_plain)
    assert torch.equal(rng_hooked, rng_plain)
    for p_plain, p_hooked in zip(plain.parameters(), hooked.parameters(), strict=True):
        assert p_plain.grad is not None and p_hooked.grad is not None
        assert torch.equal(p_hooked.grad, p_plain.grad)


def test_forward_hooks_raise_contract_errors_and_enforce_shared_symbols() -> None:
    """Requirement: §9.6 — hooks enforce input/output contracts and shared pre/post symbols."""
    hooked = _StochasticProj()
    PortValidator.attach_hooks(hooked, _TOY_IN_PORTS, _TOY_OUT_PORTS, "toy.proj", {"D": 8})

    with pytest.raises(ShapeMismatchError, match=r"toy\.proj"):
        hooked(torch.randn(2, 5, 16))
    with pytest.raises(DTypeMismatchError, match=r"toy\.proj"):
        hooked(torch.ones(2, 5, 8, dtype=torch.int64))
    with pytest.raises(MissingInputError, match=r"toy\.proj"):
        hooked(None)  # type: ignore[arg-type]

    bad_mod = _BadOutputModule({"wrong_port": torch.randn(2, 5, 4)})
    PortValidator.attach_hooks(bad_mod, _TOY_IN_PORTS[:1], _TOY_OUT_PORTS, "toy.bad_out")
    with pytest.raises(OutputContractError, match=r"toy\.bad_out"):
        bad_mod(torch.randn(2, 5, 8))

    same_sym_in = (PortSpec("tokens", ("B", "T", "D"), "floating"),)
    same_sym_out = (PortSpec("output", ("B", "T", "D"), "floating"),)
    sym_mod = _BadOutputModule(torch.randn(2, 5, 8))
    PortValidator.attach_hooks(sym_mod, same_sym_in, same_sym_out, "toy.shared_sym")
    assert sym_mod(torch.randn(2, 5, 8)).shape == (2, 5, 8)

    sym_mod.payload = torch.randn(2, 5, 4)
    with pytest.raises(ShapeMismatchError, match=r"D=8"):
        sym_mod(torch.randn(2, 5, 8))
