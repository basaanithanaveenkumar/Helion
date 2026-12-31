"""Pure-PyTorch sigmoidal scaling-law fitter for ScaleRL (arXiv:2510.13786)."""

import math
from collections.abc import Mapping, Sequence

import torch
import torch.nn.functional as F
from loguru import logger
from torch import Tensor

from helion.rl.config.scale_rl_config import ScaleRlConfig


def _validate_1d_floats(values: Sequence[float] | Tensor, name: str) -> Tensor:
    """Validate a 1D numeric sequence or tensor (rejecting bools/NaNs/Infs)."""
    if isinstance(values, Tensor):
        if values.dtype == torch.bool:
            raise ValueError(f"{name} must not have bool dtype.")
        tensor = values.detach().to(dtype=torch.float64)
    else:
        raw = list(values)
        if any(isinstance(v, bool) for v in raw):
            raise ValueError(f"{name} must not contain bool values.")
        tensor = torch.tensor(raw, dtype=torch.float64)
    if tensor.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {tuple(tensor.shape)}.")
    if not torch.all(torch.isfinite(tensor)):
        raise ValueError(f"{name} must contain only finite values.")
    return tensor


class ScaleRlFitter:
    """Fits R(C) = R0 + (A - R0) / (1 + (C_mid / C)^B) using pure PyTorch."""

    def __init__(self, config: ScaleRlConfig | None = None) -> None:
        """Store configuration and initialize empty fitted parameter state."""
        self.config = config if config is not None else ScaleRlConfig()
        self._last_params: dict[str, float] | None = None

    def _validate_observations(
        self,
        compute: Sequence[float] | Tensor,
        pass_rate: Sequence[float] | Tensor,
    ) -> tuple[Tensor, Tensor]:
        c_tensor = _validate_1d_floats(compute, "compute")
        r_tensor = _validate_1d_floats(pass_rate, "pass_rate")
        if c_tensor.shape[0] != r_tensor.shape[0]:
            raise ValueError("compute and pass_rate must have equal lengths.")
        if c_tensor.shape[0] < 4:
            raise ValueError("At least 4 (compute, pass_rate) observations are required.")
        if not torch.all(c_tensor > 0.0):
            raise ValueError("All compute values must be strictly positive (C > 0).")
        if not torch.all((r_tensor >= 0.0) & (r_tensor <= 1.0)):
            raise ValueError("All pass_rate values must lie in [0.0, 1.0].")
        return c_tensor, r_tensor

    def _unpack_params(
        self, raw_r0: Tensor, raw_a: Tensor, log_c_mid: Tensor, raw_b: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        r0_min = self.config.r0_min
        r0 = r0_min + (1.0 - r0_min) * torch.sigmoid(raw_r0)  # ()
        asymptote_a = r0 + (1.0 - r0) * torch.sigmoid(raw_a)  # ()
        c_mid = torch.exp(log_c_mid.clamp(min=-20.0, max=40.0))  # ()
        slope_b = F.softplus(raw_b) + 1e-4  # ()
        return r0, asymptote_a, c_mid, slope_b

    def _init_raw_params(self, c_tensor: Tensor, r_tensor: Tensor) -> list[Tensor]:
        torch.manual_seed(self.config.seed)
        r0_min = self.config.r0_min
        y_min = float(r_tensor.min().item())
        y_max = float(r_tensor.max().item())
        r0_init = min(max((y_min - r0_min) / max(1.0 - r0_min, 1e-6), 0.02), 0.95)
        a_init = min(max((y_max - y_min) / max(1.0 - y_min, 1e-6), 0.05), 0.98)
        raw_r0 = torch.tensor(math.log(r0_init / (1.0 - r0_init)), dtype=torch.float64)
        raw_a = torch.tensor(math.log(a_init / (1.0 - a_init)), dtype=torch.float64)
        log_c_mid = torch.tensor(float(torch.log(c_tensor).median().item()), dtype=torch.float64)
        raw_b = torch.tensor(0.55, dtype=torch.float64)
        for param in (raw_r0, raw_a, log_c_mid, raw_b):
            param.requires_grad_(True)
        return [raw_r0, raw_a, log_c_mid, raw_b]

    def _sigmoid_curve(
        self, c_tensor: Tensor, r0: Tensor, asymptote_a: Tensor, c_mid: Tensor, slope_b: Tensor
    ) -> Tensor:
        log_ratio = slope_b * (torch.log(c_mid) - torch.log(c_tensor))  # (N,)
        denom = 1.0 + torch.exp(log_ratio.clamp(min=-60.0, max=60.0))  # (N,)
        return r0 + (asymptote_a - r0) / denom  # (N,)

    def fit(
        self,
        compute: Sequence[float] | Tensor,
        pass_rate: Sequence[float] | Tensor,
    ) -> dict[str, float]:
        """Fit ScaleRL sigmoidal parameters to observed (compute, pass_rate) points."""
        c_tensor, r_tensor = self._validate_observations(compute, pass_rate)
        params = self._init_raw_params(c_tensor, r_tensor)
        optimizer = torch.optim.Adam(params, lr=self.config.fit_lr)
        for _ in range(self.config.max_fit_steps):
            optimizer.zero_grad(set_to_none=True)
            r0, asym_a, c_mid, slope_b = self._unpack_params(*params)
            pred = self._sigmoid_curve(c_tensor, r0, asym_a, c_mid, slope_b)  # (N,)
            loss = F.mse_loss(pred, r_tensor)  # ()
            loss.backward()
            optimizer.step()
        return self._summarize_fit(c_tensor, r_tensor, params)

    def _summarize_fit(
        self, c_tensor: Tensor, r_tensor: Tensor, params: list[Tensor]
    ) -> dict[str, float]:
        with torch.no_grad():
            r0, asym_a, c_mid, slope_b = self._unpack_params(*params)
            pred = self._sigmoid_curve(c_tensor, r0, asym_a, c_mid, slope_b)  # (N,)
            mse = float(F.mse_loss(pred, r_tensor).item())
            ss_res = float(torch.sum((r_tensor - pred) ** 2).item())
            ss_tot = float(torch.sum((r_tensor - r_tensor.mean()) ** 2).item())
            r_squared = 1.0 - (ss_res / ss_tot) if ss_tot > 0.0 else 1.0
        result = {
            "r0": float(r0.item()),
            "asymptote_a": float(asym_a.item()),
            "c_mid": float(c_mid.item()),
            "slope_b": float(slope_b.item()),
            "r_squared": r_squared,
            "mse": mse,
        }
        self._last_params = result
        logger.debug("ScaleRL fit: A={:.4f}, C_mid={:.2f}, B={:.3f}, R2={:.4f}",
                     result["asymptote_a"], result["c_mid"], result["slope_b"], r_squared)
        return result

    def predict(
        self,
        compute: Sequence[float] | Tensor,
        params: Mapping[str, float] | None = None,
    ) -> Tensor:
        """Predict pass rates at given compute budgets using fitted or provided parameters."""
        fit_params = params if params is not None else self._last_params
        if fit_params is None:
            raise RuntimeError("No fitted parameters available. Call fit() first.")
        c_tensor = _validate_1d_floats(compute, "compute")
        if not torch.all(c_tensor > 0.0):
            raise ValueError("All compute values must be strictly positive (C > 0).")
        c_mid_val = float(fit_params["c_mid"])
        if not math.isfinite(c_mid_val) or c_mid_val <= 0.0:
            raise ValueError(f"c_mid must be finite and strictly positive, got {c_mid_val}.")
        r0 = torch.tensor(float(fit_params["r0"]), dtype=torch.float64)
        asym_a = torch.tensor(float(fit_params["asymptote_a"]), dtype=torch.float64)
        c_mid = torch.tensor(c_mid_val, dtype=torch.float64)
        slope_b = torch.tensor(float(fit_params["slope_b"]), dtype=torch.float64)
        preds = self._sigmoid_curve(c_tensor, r0, asym_a, c_mid, slope_b)  # (N,)
        if isinstance(compute, Tensor) and compute.is_floating_point():
            return preds.to(dtype=compute.dtype)
        return preds

    def compare_algorithms(
        self,
        runs: Mapping[str, tuple[Sequence[float] | Tensor, Sequence[float] | Tensor]],
    ) -> list[dict[str, float | str]]:
        """Fit multiple RL algorithms and rank by asymptotic ceiling A then C_mid."""
        if not runs:
            raise ValueError("runs must contain at least one algorithm entry.")
        rows: list[dict[str, float | str]] = []
        for name, (compute, pass_rate) in runs.items():
            fit_result = self.fit(compute, pass_rate)
            rows.append({"algorithm": name, **fit_result})
        # Round asymptote_a to 1e-3 so tiny optimizer noise breaks ties via lower c_mid.
        rows.sort(key=lambda row: (-round(float(row["asymptote_a"]), 3), float(row["c_mid"])))
        return rows
