"""
Equilibrium kernel solvers for Gaussian-Volterra models.

Two complementary approaches:
1. Direct operator solve: discretise (Id - alpha*D_nu*I) phi = D_nu*K and
   solve the resulting linear system with scipy.linalg.solve.
2. Selected-branch construction: implement the paper's two-step method using
   Q_{c_alpha} and the Neumann-series correction eta_alpha.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import lstsq as linalg_lstsq
from typing import Optional, Tuple

from .operators import (
    GammaHorizon, DeltaHorizon,
    apply_D_nu, apply_I, apply_Q_c, apply_Q_c_H,
    apply_H, apply_S_nu_vectorized,
    build_equilibrium_matrix, weighted_sup_norm,
)
from .kernels import compute_alpha_params


# ─────────────────────────────────────────────────────────────────
#  Direct operator solve
# ─────────────────────────────────────────────────────────────────

def solve_equilibrium_direct(
    K_vals: np.ndarray,
    tau_grid: np.ndarray,
    horizon: GammaHorizon | DeltaHorizon,
    G_prime_vals: np.ndarray,
    G0: float,
    alpha: float,
    lam_grid: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float]:
    """
    Solve the equilibrium equation directly by linear system:

        (Id - alpha * D_nu * I) phi_alpha = D_nu * K

    Discretises the left-hand operator into a matrix and solves M @ phi = rhs.

    Parameters
    ----------
    K_vals      : signal kernel K on tau_grid
    tau_grid    : uniform grid
    horizon     : horizon distribution
    G_prime_vals: G'(tau) on tau_grid
    G0          : G(0)
    alpha       : feedback parameter
    lam_grid    : optional lambda grid for S_nu

    Returns
    -------
    phi_alpha : equilibrium kernel on tau_grid
    residual  : sup-norm of (Id - alpha*D_nu*I)phi - D_nu*K
    """
    # Build RHS: D_nu K
    rhs = apply_D_nu(K_vals, tau_grid, horizon, lam_grid=lam_grid)

    if abs(alpha) < 1e-15:
        # No impact: phi_0 = D_nu K
        return rhs.copy(), 0.0

    # Build operator matrix
    M = build_equilibrium_matrix(tau_grid, horizon, G_prime_vals, G0, alpha, lam_grid=lam_grid)

    # Solve M @ phi = rhs using lstsq for robustness with near-singular
    # operator matrices that arise from rough kernels (exp_5 regime).
    phi, *_ = linalg_lstsq(M, rhs)

    # Compute residual
    res = M @ phi - rhs
    residual = float(np.max(np.abs(res)))

    return phi, residual


# ─────────────────────────────────────────────────────────────────
#  Selected-branch construction
# ─────────────────────────────────────────────────────────────────

def construct_selected_branch(
    K_vals: np.ndarray,
    tau_grid: np.ndarray,
    horizon: GammaHorizon | DeltaHorizon,
    G_prime_vals: np.ndarray,
    G0: float,
    alpha: float,
    max_terms: int = 100,
    tol: float = 1e-10,
    lam_grid: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float, float, dict]:
    """
    Construct the selected decaying equilibrium branch as described in the paper.

    Two-step construction:
    Step 1. Q_{c_alpha} K  (Abel-type pseudoinverse applied to K)
    Step 2. eta_alpha = sum_{m>=0} d_alpha^{m+1} (Q_{c_alpha} H)^m Q_{c_alpha} H Q_{c_alpha} K
    Result: phi_alpha = (Q_{c_alpha} K + eta_alpha) / (1 + alpha*G0)

    Parameters
    ----------
    K_vals      : signal kernel K on tau_grid
    tau_grid    : grid
    horizon     : horizon distribution
    G_prime_vals: G'(tau)
    G0          : G(0)
    alpha       : feedback parameter
    max_terms   : max Neumann-series terms
    tol         : convergence tolerance
    lam_grid    : lambda grid for S_nu

    Returns
    -------
    phi_alpha  : selected equilibrium kernel on tau_grid
    c_alpha    : contraction parameter
    d_alpha    : transient-correction parameter
    diagnostics: dict with Neumann norms etc.
    """
    c_alpha, d_alpha = compute_alpha_params(alpha, G0)
    denom = 1.0 + alpha * G0

    # Step 1: Q_{c_alpha} K
    Q_K = apply_Q_c(K_vals, tau_grid, horizon, c_alpha,
                    max_terms=max_terms, tol=tol, lam_grid=lam_grid)

    # Instantaneous impact only (G' = 0 everywhere)
    G_prime_zero = np.allclose(G_prime_vals, 0.0)

    if G_prime_zero:
        # No transient correction needed
        eta_alpha = np.zeros_like(tau_grid)
        neumann_norms = []
    else:
        # Step 2: Neumann series for eta_alpha
        # eta_alpha = sum_{m>=0} d_alpha^{m+1} (Q_c H)^m Q_c H Q_c K
        QHQ_K = apply_Q_c_H(Q_K, tau_grid, horizon, G_prime_vals, G0,
                              c_alpha, max_terms=max_terms, tol=tol, lam_grid=lam_grid)

        eta_alpha = d_alpha * QHQ_K.copy()
        current = QHQ_K.copy()
        neumann_norms = [float(np.max(np.abs(eta_alpha)))]

        for m in range(1, max_terms):
            current = apply_Q_c_H(current, tau_grid, horizon, G_prime_vals, G0,
                                   c_alpha, max_terms=max_terms, tol=tol, lam_grid=lam_grid)
            increment = d_alpha ** (m + 1) * current
            eta_alpha = eta_alpha + increment
            norm_inc = float(np.max(np.abs(increment)))
            neumann_norms.append(norm_inc)
            if norm_inc < tol:
                break

    phi_alpha = (Q_K + eta_alpha) / denom

    diagnostics = {
        "c_alpha": c_alpha,
        "d_alpha": d_alpha,
        "denom": denom,
        "neumann_norms": neumann_norms,
        "Q_K_norm": float(np.max(np.abs(Q_K))),
        "eta_norm": float(np.max(np.abs(eta_alpha))),
    }

    return phi_alpha, c_alpha, d_alpha, diagnostics


# ─────────────────────────────────────────────────────────────────
#  Q_c identity check
# ─────────────────────────────────────────────────────────────────

def verify_Q_c_identity(
    h_vals: np.ndarray,
    tau_grid: np.ndarray,
    horizon: GammaHorizon | DeltaHorizon,
    c: float,
    G_prime_vals: Optional[np.ndarray] = None,
    G0: Optional[float] = None,
    lam_grid: Optional[np.ndarray] = None,
    tol: float = 1e-10,
) -> float:
    """
    Verify the identity (Id - c * S_nu) Q_c h = D_nu h.

    Returns the sup-norm of the residual.
    """
    from .operators import apply_Q_c, apply_S_nu_vectorized
    Q_h = apply_Q_c(h_vals, tau_grid, horizon, c, tol=tol, lam_grid=lam_grid)
    S_Q_h = apply_S_nu_vectorized(Q_h, tau_grid, horizon, lam_grid=lam_grid)
    D_h = apply_D_nu(h_vals, tau_grid, horizon, lam_grid=lam_grid)

    residual = (Q_h - c * S_Q_h) - D_h
    return float(np.max(np.abs(residual)))


# ─────────────────────────────────────────────────────────────────
#  Equilibrium residual check
# ─────────────────────────────────────────────────────────────────

def compute_equilibrium_residual(
    phi_vals: np.ndarray,
    K_vals: np.ndarray,
    tau_grid: np.ndarray,
    horizon: GammaHorizon | DeltaHorizon,
    G_prime_vals: np.ndarray,
    G0: float,
    alpha: float,
    lam_grid: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Compute the equilibrium residual r = (Id - alpha*D_nu*I) phi - D_nu*K.

    Returns residual array on tau_grid.
    """
    I_phi = apply_I(phi_vals, tau_grid, G_prime_vals, G0)
    D_I_phi = apply_D_nu(I_phi, tau_grid, horizon, lam_grid=lam_grid)
    D_K = apply_D_nu(K_vals, tau_grid, horizon, lam_grid=lam_grid)
    return phi_vals - alpha * D_I_phi - D_K


def compute_K_alpha(
    K_vals: np.ndarray,
    phi_vals: np.ndarray,
    tau_grid: np.ndarray,
    G_prime_vals: np.ndarray,
    G0: float,
) -> np.ndarray:
    """
    Compute the signal-driven price kernel K_alpha = K + I phi_alpha.
    """
    return K_vals + apply_I(phi_vals, tau_grid, G_prime_vals, G0)


# ─────────────────────────────────────────────────────────────────
#  Aggregation identity
# ─────────────────────────────────────────────────────────────────

def compute_individual_kernel(
    lam: float,
    K_vals: np.ndarray,
    phi_vals: np.ndarray,
    tau_grid: np.ndarray,
    G_prime_vals: np.ndarray,
    G0: float,
    alpha: float,
) -> np.ndarray:
    """
    Compute the individual-horizon kernel for horizon lambda.

    Delta_lambda f(tau) = f(tau + lambda) - f(tau)
    pi_kernel(tau; lambda) = Delta_lambda(K + alpha * I phi_alpha)(tau)

    Parameters
    ----------
    lam   : specific horizon value
    K_vals, phi_vals, tau_grid, G_prime_vals, G0, alpha: model objects

    Returns
    -------
    kernel : array on tau_grid
    """
    K_alpha = compute_K_alpha(K_vals, phi_vals, tau_grid, G_prime_vals, G0)
    # Delta_lam K_alpha(tau) = K_alpha(tau + lam) - K_alpha(tau)
    K_alpha_shifted = np.interp(tau_grid + lam, tau_grid, K_alpha, left=0.0, right=0.0)
    return K_alpha_shifted - K_alpha


def verify_aggregation_identity_deterministic(
    K_vals: np.ndarray,
    phi_vals: np.ndarray,
    tau_grid: np.ndarray,
    horizon: GammaHorizon | DeltaHorizon,
    G_prime_vals: np.ndarray,
    G0: float,
    alpha: float,
    lam_grid: Optional[np.ndarray] = None,
) -> float:
    """
    Deterministic kernel-level aggregation identity check.

    Verifies: D_nu(K + alpha * I phi_alpha) = phi_alpha

    Returns the sup-norm of the discrepancy.
    """
    K_alpha = compute_K_alpha(K_vals, phi_vals, tau_grid, G_prime_vals, G0)
    # K_alpha_total = K + alpha * I phi_alpha = K + alpha*(G0*phi + H*phi)
    # But K_alpha as computed above is K + G0*phi + H*phi (i.e., K + I*phi)
    # The aggregation identity uses K + alpha * I phi, not K + I phi
    alpha_I_phi = alpha * apply_I(phi_vals, tau_grid, G_prime_vals, G0)
    K_plus_alpha_I_phi = K_vals + alpha_I_phi
    D_K_alpha = apply_D_nu(K_plus_alpha_I_phi, tau_grid, horizon, lam_grid=lam_grid)
    diff = D_K_alpha - phi_vals
    return float(np.max(np.abs(diff)))
