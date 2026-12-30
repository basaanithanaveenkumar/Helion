"""Unit tests for fused SiLU-multiply activation kernel and eager fallback."""

import pytest
import torch
import torch.nn.functional as F

from helion.nn.layers.feedforward.fused_silu_mul import fused_silu_mul


@pytest.mark.parametrize(
    ("dtype", "atol", "rtol"),
    [
        (torch.float32, 1e-6, 1e-6),
        (torch.float16, 1e-3, 1e-3),
        (torch.bfloat16, 1e-2, 1e-2),
    ],
)
def test_fused_silu_mul_forward_and_backward_equivalence(
    dtype: torch.dtype,
    atol: float,
    rtol: float,
) -> None:
    """fused_silu_mul matches F.silu(g) * u forward and backward on 3D (B, T, 2*H) inputs."""
    torch.manual_seed(42)
    batch_size, seq_len, hidden = 2, 7, 16
    base = torch.randn(batch_size, seq_len, 2 * hidden, dtype=dtype)

    x_fused = base.clone().requires_grad_(True)
    x_ref = base.clone().requires_grad_(True)

    out_fused = fused_silu_mul(x_fused)
    g, u = x_ref.chunk(2, dim=-1)
    out_ref = F.silu(g) * u

    assert out_fused.shape == (batch_size, seq_len, hidden)
    assert out_fused.dtype == dtype
    torch.testing.assert_close(out_fused, out_ref, atol=atol, rtol=rtol)

    grad_out = torch.randn_like(out_fused)
    out_fused.backward(grad_out)
    out_ref.backward(grad_out)

    assert x_fused.grad is not None and x_ref.grad is not None
    assert x_fused.grad.shape == (batch_size, seq_len, 2 * hidden)
    torch.testing.assert_close(x_fused.grad, x_ref.grad, atol=atol, rtol=rtol)


def test_fused_silu_mul_non_contiguous_and_odd_dim_error() -> None:
    """Handles non-contiguous transposed inputs and rejects odd last dimensions."""
    x_nc = torch.randn(4, 3, 16).transpose(0, 1)
    assert not x_nc.is_contiguous()
    g, u = x_nc.chunk(2, dim=-1)
    torch.testing.assert_close(fused_silu_mul(x_nc), F.silu(g) * u, atol=1e-6, rtol=1e-6)

    with pytest.raises(ValueError, match="even last dim"):
        fused_silu_mul(torch.randn(2, 3, 7))


def test_triton_kernels_compile_to_sm120_ttir() -> None:
    """Both Triton JIT kernels have no forbidden annotations and compile to SM120 TTIR."""
    triton = pytest.importorskip("triton")
    tc = triton.compiler
    import importlib

    from triton._C.libtriton import ir
    from triton.backends.compiler import GPUTarget
    from triton.backends.nvidia.compiler import CUDABackend
    from triton.compiler.code_generator import ast_to_ttir

    mod = importlib.import_module("helion.nn.layers.feedforward.fused_silu_mul")

    if not mod._HAS_TRITON:
        pytest.skip("Triton unavailable")
    backend = CUDABackend(GPUTarget("cuda", 120, 32))
    options = backend.parse_options({})
    specs = [
        (
            mod._silu_mul_fwd_kernel,
            {
                "gate_up_ptr": "*bf16", "out_ptr": "*bf16", "n_rows": "i32",
                "hidden": "i32", "stride_in_row": "i32", "stride_out_row": "i32",
            },
        ),
        (
            mod._silu_mul_bwd_kernel,
            {
                "grad_out_ptr": "*bf16", "gate_up_ptr": "*bf16", "grad_in_ptr": "*bf16",
                "n_rows": "i32", "hidden": "i32", "stride_dy_row": "i32",
                "stride_in_row": "i32", "stride_dx_row": "i32",
            },
        ),
    ]
    for fn, sig in specs:
        ann = getattr(fn.fn, "__annotations__", {})
        assert set(ann) <= {"BLOCK"}, f"Forbidden Triton JIT annotations on {fn}: {ann}"
        src = tc.ASTSource(
            fn=fn, signature={**sig, "BLOCK": "constexpr"}, constexprs={"BLOCK": 1024}
        )
        ctx = ir.context()
        ir.load_dialects(ctx)
        backend.load_dialects(ctx)
        ttir = ast_to_ttir(
            fn, src, context=ctx, options=options,
            codegen_fns=backend.get_codegen_implementation(options),
            module_map=backend.get_module_map(),
        )
        assert "tt.func" in str(ttir)
