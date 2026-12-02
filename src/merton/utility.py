"""Constant relative risk aversion (CRRA) utility and certainty equivalents.

U(W) = W^(1-gamma) / (1-gamma) for gamma != 1, and U(W) = log W for gamma = 1.

All functions work from *log* wealth, which is what the environments track:
it keeps wealth strictly positive and avoids overflow for large gamma.
They accept NumPy arrays or PyTorch tensors (torch inputs stay differentiable).
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.special import logsumexp


def check_gamma(gamma: float) -> None:
    """Raise if the relative risk aversion is not strictly positive."""
    if not gamma > 0:
        raise ValueError(f"relative risk aversion must be positive, got {gamma}")


def crra_from_log_wealth(log_w, gamma: float):
    """CRRA utility U(W) evaluated at W = exp(log_w)."""
    check_gamma(gamma)
    if gamma == 1.0:
        return log_w
    a = 1.0 - gamma
    exp = torch.exp if isinstance(log_w, torch.Tensor) else np.exp
    return exp(a * log_w) / a


def inverse_crra_log(utility: float, gamma: float) -> float:
    """log U^{-1}(u): the log wealth whose CRRA utility equals ``utility``."""
    check_gamma(gamma)
    if gamma == 1.0:
        return float(utility)
    a = 1.0 - gamma
    scaled = a * float(utility)
    if scaled <= 0.0:
        raise ValueError(f"utility {utility} is outside the range of U for gamma={gamma}")
    return float(np.log(scaled) / a)


def empirical_log_ce(log_w, gamma: float) -> float:
    """Log certainty equivalent log U^{-1}(mean U(W)) from samples of log wealth.

    Uses log-sum-exp, so it is stable even when individual utilities under- or
    overflow in floating point.
    """
    check_gamma(gamma)
    x = _as_float64(log_w).ravel()
    if gamma == 1.0:
        return float(x.mean())
    a = 1.0 - gamma
    return float((logsumexp(a * x) - np.log(x.size)) / a)


def _as_float64(x) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().to(torch.float64).numpy()
    return np.asarray(x, dtype=np.float64)
