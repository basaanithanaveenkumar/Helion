"""Pure-PyTorch scaling-law fitter for RPT Section 4.2 Eq. 5."""

import math

import torch
import torch.nn.functional as F
from torch import Tensor


def _validate_series(
    compute_budgets: list[float] | tuple[float, ...],
    performances: list[float] | tuple[float, ...],
) -> tuple[Tensor, Tensor]:
    """Validate compute budgets and performance values and convert to float64 tensors."""
    if len(compute_budgets) != len(performances):
        raise ValueError(
            f"Length mismatch: {len(compute_budgets)} compute budgets vs "
            f"{len(performances)} performances."
        )
    if len(compute_budgets) < 3:
        raise ValueError(f"At least 3 data points are required, got {len(compute_budgets)}.")
    if any(not math.isfinite(c) or c <= 0.0 for c in compute_budgets):
        raise ValueError("All compute_budgets must be finite and strictly positive.")
    if any(not math.isfinite(p) for p in performances):
        raise ValueError("All performances must be finite.")
    return (
        torch.tensor(compute_budgets, dtype=torch.float64),
        torch.tensor(performances, dtype=torch.float64),
    )


def _solve_linear_asymptote(
    log_c: Tensor,
    y: Tensor,
    alpha: float,
) -> tuple[float, float, float]:
    """Given ``alpha``, solve closed-form least squares for ``y = A * exp(-alpha * log_c) + P*``."""
    basis = torch.exp(-alpha * log_c)
    design = torch.stack([basis, torch.ones_like(basis)], dim=-1)
    coeffs = torch.linalg.lstsq(design, y.unsqueeze(-1)).solution.squeeze(-1)
    amplitude = float(coeffs[0].item())
    asymptote = float(coeffs[1].item())
    preds = amplitude * basis + asymptote
    sse = float(((y - preds) ** 2).sum().item())
    return amplitude, asymptote, sse


def _grid_search_alpha(log_c: Tensor, y: Tensor) -> float:
    """Find a coarse initial ``alpha`` minimizing closed-form least-squares SSE."""
    best_alpha = 0.5
    best_sse = float("inf")
    for step_idx in range(1, 100):
        cand = 0.02 * step_idx
        _, _, sse = _solve_linear_asymptote(log_c, y, cand)
        if sse < best_sse:
            best_sse = sse
            best_alpha = cand
    return best_alpha


def _refine_alpha(
    log_c: Tensor,
    y: Tensor,
    init_alpha: float,
    max_iters: int,
    lr: float,
) -> float:
    """Refine ``alpha > 0`` with Adam on the variable-projection least-squares objective."""
    raw_alpha = torch.tensor(
        math.log(math.expm1(max(init_alpha, 1e-4))), dtype=torch.float64, requires_grad=True
    )
    optimizer = torch.optim.Adam([raw_alpha], lr=lr)
    prev_loss = float("inf")
    for _ in range(max_iters):
        optimizer.zero_grad()
        alpha_t = F.softplus(raw_alpha) + 1e-5
        basis = torch.exp(-alpha_t * log_c)
        design = torch.stack([basis, torch.ones_like(basis)], dim=-1)
        coeffs = torch.linalg.lstsq(design, y.unsqueeze(-1)).solution.squeeze(-1)
        loss = ((y - (design @ coeffs)) ** 2).mean()
        loss.backward()
        optimizer.step()
        curr_loss = float(loss.detach().item())
        if abs(prev_loss - curr_loss) < 1e-12:
            break
        prev_loss = curr_loss
    return float((F.softplus(raw_alpha.detach()) + 1e-5).item())


class RptScalingLawFitter:
    """Fits ``P(C) = A / C**alpha + P_star`` using pure PyTorch/math (no scipy)."""

    def __init__(self, max_iters: int = 2000, lr: float = 0.05) -> None:
        """Initialize optimization iteration budget and learning rate."""
        if max_iters < 1:
            raise ValueError(f"max_iters must be >= 1, got {max_iters}.")
        if lr <= 0.0:
            raise ValueError(f"lr must be > 0, got {lr}.")
        self.max_iters = int(max_iters)
        self.lr = float(lr)

    def fit(
        self,
        compute_budgets: list[float] | tuple[float, ...],
        performances: list[float] | tuple[float, ...],
    ) -> dict[str, float]:
        """Fit scaling-law parameters and return amplitude, alpha, asymptote, and R^2."""
        c, y = _validate_series(compute_budgets, performances)
        log_c = torch.log(c)
        init_alpha = _grid_search_alpha(log_c, y)
        alpha_final = _refine_alpha(log_c, y, init_alpha, self.max_iters, self.lr)
        amplitude, asymptote, sse_final = _solve_linear_asymptote(log_c, y, alpha_final)
        sst = float(((y - y.mean()) ** 2).sum().item())
        r_squared = 1.0 - (sse_final / sst) if sst > 0.0 else 1.0
        rmse = math.sqrt(sse_final / float(y.numel()))
        return {
            "amplitude": amplitude,
            "alpha": alpha_final,
            "asymptote": asymptote,
            "r_squared": r_squared,
            "rmse": rmse,
        }

    def fit_splits(
        self,
        compute_budgets: list[float] | tuple[float, ...],
        split_performances: dict[str, list[float] | tuple[float, ...]],
    ) -> dict[str, dict[str, float]]:
        """Fit separate scaling laws for easy/medium/hard difficulty splits."""
        return {
            split_name: self.fit(compute_budgets, values)
            for split_name, values in split_performances.items()
        }
