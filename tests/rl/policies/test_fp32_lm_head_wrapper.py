"""Unit tests for Fp32LmHeadWrapper."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from helion.rl.policies.fp32_lm_head_wrapper import Fp32LmHeadWrapper


def test_fp32_lm_head_wrapper_bf16_returns_strict_fp32_without_mutating_weights() -> None:
    """BF16 input + BF16 nn.Linear produces strict float32 outputs without mutating weight dtype."""
    torch.manual_seed(7)
    lm_head = nn.Linear(8, 16, bias=True).to(dtype=torch.bfloat16)
    wrapper = Fp32LmHeadWrapper(lm_head)
    hidden = torch.randn(2, 4, 8, dtype=torch.bfloat16)

    out = wrapper(hidden)

    assert set(out.keys()) == {"logits", "log_probs"}
    assert out["logits"].dtype == torch.float32
    assert out["log_probs"].dtype == torch.float32
    assert out["logits"].shape == (2, 4, 16)
    assert out["log_probs"].shape == (2, 4, 16)
    assert lm_head.weight.dtype == torch.bfloat16
    assert lm_head.bias is not None and lm_head.bias.dtype == torch.bfloat16

    expected_logits = F.linear(hidden.float(), lm_head.weight.float(), lm_head.bias.float())
    expected_log_probs = F.log_softmax(expected_logits, dim=-1)
    assert torch.allclose(out["logits"], expected_logits, atol=1e-6)
    assert torch.allclose(out["log_probs"], expected_log_probs, atol=1e-6)


def test_fp32_lm_head_wrapper_gathers_target_ids_in_fp32() -> None:
    """Providing target_ids returns float32 token_log_probs gathered along vocab dim."""
    torch.manual_seed(11)
    lm_head = nn.Linear(6, 12, bias=False).to(dtype=torch.bfloat16)
    wrapper = Fp32LmHeadWrapper(lm_head)
    hidden = torch.randn(3, 5, 6, dtype=torch.bfloat16)
    target_ids = torch.randint(0, 12, (3, 5), dtype=torch.long)

    out = wrapper(hidden, target_ids=target_ids)

    assert "token_log_probs" in out
    assert out["token_log_probs"].dtype == torch.float32
    assert out["token_log_probs"].shape == (3, 5)
    expected = out["log_probs"].gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
    assert torch.allclose(out["token_log_probs"], expected, atol=1e-6)


def test_fp32_lm_head_wrapper_supports_non_linear_callable_module() -> None:
    """Wrapper works with arbitrary nn.Module projections, not just nn.Linear."""
    torch.manual_seed(13)

    class CustomHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(nn.Linear(4, 4), nn.Tanh(), nn.Linear(4, 10))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)

    head = CustomHead()
    wrapper = Fp32LmHeadWrapper(head)
    hidden = torch.randn(2, 3, 4, dtype=torch.float32)

    out = wrapper(hidden)
    assert out["logits"].dtype == torch.float32
    assert out["log_probs"].dtype == torch.float32
    assert out["logits"].shape == (2, 3, 10)


def test_fp32_lm_head_wrapper_gradients_flow_to_inputs_and_weights() -> None:
    """Gradients flow cleanly back to both hidden_states and lm_head.weight."""
    torch.manual_seed(19)
    lm_head = nn.Linear(6, 10, bias=True).to(dtype=torch.bfloat16)
    wrapper = Fp32LmHeadWrapper(lm_head)
    hidden = torch.randn(2, 3, 6, dtype=torch.bfloat16, requires_grad=True)
    target_ids = torch.randint(0, 10, (2, 3), dtype=torch.long)

    out = wrapper(hidden, target_ids=target_ids)
    loss = -out["token_log_probs"].mean()
    loss.backward()

    assert hidden.grad is not None
    assert lm_head.weight.grad is not None
    assert torch.isfinite(hidden.grad).all()
    assert torch.isfinite(lm_head.weight.grad).all()
    assert lm_head.weight.grad.abs().sum().item() > 0.0


def test_fp32_lm_head_wrapper_invalid_target_ids_shape_raises_value_error() -> None:
    """Mismatched target_ids shape raises ValueError."""
    lm_head = nn.Linear(4, 8)
    wrapper = Fp32LmHeadWrapper(lm_head)
    hidden = torch.randn(2, 3, 4)
    bad_target_ids = torch.zeros((2, 4), dtype=torch.long)

    with pytest.raises(ValueError):
        wrapper(hidden, target_ids=bad_target_ids)
