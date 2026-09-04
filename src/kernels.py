"""
Kernel families for Gaussian-Volterra equilibrium experiments.

Implements:
- OU signal kernel: K(t) = exp(-gamma*t)
- Rough signal kernel: K(t) = t^a * exp(-mu*t),  a = H - 1/2 in (-1/2, 0)
- OU-type impact kernel: G(t) = 1 - Theta + Theta*exp(-kappa*t)
- Constant impact kernel: G(t) = c  (G' = 0)
"""

from __future__ import annotations

import numpy as np
from typing import Tuple


# ─────────────────────────────────────────────────────────────────
#  Signal kernels
# ─────────────────────────────────────────────────────────────────

def ou_signal_kernel(tau: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """
    OU (Ornstein-Uhlenbeck) signal kernel.

    K(tau) = exp(-gamma * tau)

    Parameters
    ----------
    tau   : grid of non-negative tau values
    gamma : mean-reversion speed (>0)
    """
    assert gamma > 0, "gamma must be positive"
    return np.exp(-gamma * tau)


def rough_signal_kernel(
    tau: np.ndarray,
    H: float = 0.2,
    mu: float = 1.0,
    tau_min: float = 1e-6,
) -> np.ndarray:
    """
    Rough signal kernel.

    K(tau) = tau^a * exp(-mu * tau),   a = H - 1/2 in (-1/2, 0)

    Clamps tau to tau_min to avoid division by zero.

    Parameters
    ----------
    tau     : grid of non-negative tau values
    H       : Hurst exponent in (0, 1/2)
    mu      : decay rate (>0)
    tau_min : minimum tau to avoid singularity at 0
    """
    assert 0.0 < H < 0.5, "H must be in (0, 1/2) for rough kernel"
    assert mu > 0, "mu must be positive"
    a = H - 0.5  # exponent in (-1/2, 0)
    tau_safe = np.maximum(tau, tau_min)
    return tau_safe ** a * np.exp(-mu * tau_safe)


# ─────────────────────────────────────────────────────────────────
#  Impact kernels
# ─────────────────────────────────────────────────────────────────

def ou_impact_kernel(
    tau: np.ndarray,
    Theta: float = 0.3,
    kappa: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    OU-type (transient) impact kernel and its derivative.

    G(t)  = 1 - Theta + Theta * exp(-kappa * t)
    G'(t) = -Theta * kappa * exp(-kappa * t)
    G(0)  = 1

    Parameters
    ----------
    tau   : grid
    Theta : transient fraction in [0, 1/2]
    kappa : decay rate (>0)

    Returns
    -------
    G_vals  : G(tau) on grid
    Gp_vals : G'(tau) on grid
    G0      : G(0) = 1
    """
    assert 0.0 <= Theta <= 0.5, "Theta must be in [0, 1/2]"
    assert kappa > 0, "kappa must be positive"
    G_vals = (1.0 - Theta) + Theta * np.exp(-kappa * tau)
    Gp_vals = -Theta * kappa * np.exp(-kappa * tau)
    G0 = 1.0
    return G_vals, Gp_vals, G0


def ou_impact_kernel_scaled(
    tau: np.ndarray,
    Theta: float = 0.3,
    kappa: float = 1.0,
    scale: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Scaled OU-type impact kernel.

    G(t)  = scale * (1 - Theta + Theta * exp(-kappa * t))
    G'(t) = scale * (-Theta * kappa * exp(-kappa * t))
    G(0)  = scale
    """
    G_vals, Gp_vals, _ = ou_impact_kernel(tau, Theta, kappa)
    return scale * G_vals, scale * Gp_vals, scale


def constant_impact_kernel(
    tau: np.ndarray,
    c: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Constant (instantaneous) impact kernel.

    G(t) = c  for all t >= 0
    G'(t) = 0
    G(0) = c

    Parameters
    ----------
    tau : grid
    c   : constant value (>0)

    Returns
    -------
    G_vals  : c * ones
    Gp_vals : zeros
    G0      : c
    """
    assert c > 0, "c must be positive"
    G_vals = c * np.ones_like(tau)
    Gp_vals = np.zeros_like(tau)
    G0 = c
    return G_vals, Gp_vals, G0


def cancellation_impact_kernel(
    tau: np.ndarray,
    alpha: float,
    Theta: float = 0.3,
    kappa: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Impact kernel satisfying the exact cancellation condition G(0)(1-alpha) = 1.

    G(0) = 1/(1-alpha)
    G(t) = G(0) * (1 - Theta + Theta * exp(-kappa * t))

    Parameters
    ----------
    tau   : grid
    alpha : feedback parameter (in [0, 1))
    Theta : transient fraction
    kappa : decay rate
    """
    assert 0.0 <= alpha < 1.0, "alpha must be in [0, 1) for cancellation"
    G0 = 1.0 / (1.0 - alpha)
    G_vals = G0 * ((1.0 - Theta) + Theta * np.exp(-kappa * tau))
    Gp_vals = G0 * (-Theta * kappa * np.exp(-kappa * tau))
    return G_vals, Gp_vals, G0


# ─────────────────────────────────────────────────────────────────
#  Grid construction utilities
# ─────────────────────────────────────────────────────────────────

def make_uniform_grid(tau_max: float = 20.0, n: int = 1000) -> np.ndarray:
    """Uniform grid on [0, tau_max] with n points."""
    return np.linspace(0.0, tau_max, n)


def make_log_uniform_grid(
    tau_min: float = 1e-4,
    tau_switch: float = 1.0,
    tau_max: float = 20.0,
    n_log: int = 200,
    n_lin: int = 500,
) -> np.ndarray:
    """
    Non-uniform grid: log-spaced near zero, linear thereafter.

    Useful for resolving singularities in rough kernels.
    """
    log_part = np.geomspace(tau_min, tau_switch, n_log, endpoint=False)
    lin_part = np.linspace(tau_switch, tau_max, n_lin)
    return np.concatenate([log_part, lin_part])


def make_lambda_grid(lam_max: float = 30.0, n: int = 500) -> np.ndarray:
    """Quadrature grid for lambda integration in S_nu."""
    return np.linspace(1e-6, lam_max, n)


# ─────────────────────────────────────────────────────────────────
#  Contraction diagnostics
# ─────────────────────────────────────────────────────────────────

def compute_alpha_params(alpha: float, G0: float) -> Tuple[float, float]:
    """
    Compute the selected-branch parameters.

    c_alpha = alpha * G(0) / (1 + alpha * G(0))
    d_alpha = alpha / (1 + alpha * G(0))

    Returns
    -------
    (c_alpha, d_alpha)
    """
    denom = 1.0 + alpha * G0
    c_alpha = alpha * G0 / denom
    d_alpha = alpha / denom
    return c_alpha, d_alpha


def cancellation_coefficient(alpha: float, G0: float) -> float:
    """
    A(alpha, G0) = [1 - (1-alpha)*G0] / [1 + alpha*G0].

    Zero if and only if G(0)*(1-alpha) = 1.
    """
    return (1.0 - (1.0 - alpha) * G0) / (1.0 + alpha * G0)


def ou_contraction_bound(Theta: float, alpha: float, G0: float) -> float:
    """
    Sufficient contraction criterion for OU benchmark.

    From paper's remark: c_alpha * Theta < 1/2.
    Returns c_alpha * Theta (should be < 0.5).
    """
    c_alpha, _ = compute_alpha_params(alpha, G0)
    return c_alpha * Theta
