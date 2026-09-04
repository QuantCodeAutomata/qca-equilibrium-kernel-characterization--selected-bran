"""
Core operators for Gaussian-Volterra equilibrium analysis.

Implements the mathematical operators:
  S_nu f(tau) = integral_0^inf f(tau+lambda) nu(dlambda)
  D_nu f      = S_nu f - f
  H f         = G' * f  (causal convolution)
  I f         = G(0)*f + H*f
  Q_c h       = sum_{n>=0} c^n S_nu^n D_nu h  (Abel-type pseudoinverse)

Supports Gamma and point-mass horizon distributions nu.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import quad
from scipy.signal import fftconvolve
from scipy.special import gamma as gamma_fn
from typing import Callable, Optional, Tuple


# ─────────────────────────────────────────────────────────────────
#  Horizon distribution helpers
# ─────────────────────────────────────────────────────────────────

class GammaHorizon:
    """
    Gamma(xi, beta) horizon distribution.

    Density: nu(dlambda) = beta^xi / Gamma(xi) * lambda^{xi-1} * exp(-beta*lambda) dlambda
    """

    def __init__(self, xi: float, beta: float) -> None:
        assert xi > 0, "shape xi must be positive"
        assert beta > 0, "rate beta must be positive"
        self.xi = xi
        self.beta = beta

    def density(self, lam: np.ndarray) -> np.ndarray:
        """Evaluate the Gamma density at lambda values."""
        xi, beta = self.xi, self.beta
        return (beta ** xi / gamma_fn(xi)) * lam ** (xi - 1) * np.exp(-beta * lam)

    def __repr__(self) -> str:
        return f"GammaHorizon(xi={self.xi}, beta={self.beta})"


class DeltaHorizon:
    """
    Point-mass horizon distribution nu = delta_ell.
    """

    def __init__(self, ell: float) -> None:
        assert ell > 0, "ell must be positive"
        self.ell = ell

    def __repr__(self) -> str:
        return f"DeltaHorizon(ell={self.ell})"


# ─────────────────────────────────────────────────────────────────
#  S_nu operator
# ─────────────────────────────────────────────────────────────────

def apply_S_nu(
    f_vals: np.ndarray,
    tau_grid: np.ndarray,
    horizon: GammaHorizon | DeltaHorizon,
    lam_max: float = 30.0,
    n_lam: int = 500,
    quad_tol: float = 1e-8,
) -> np.ndarray:
    """
    Apply the shift operator S_nu to a kernel discretised on tau_grid.

    S_nu f(tau) = integral_0^inf f(tau+lambda) nu(dlambda)

    For GammaHorizon: uses adaptive quadrature via scipy.integrate.quad.
    For DeltaHorizon:  S_nu f(tau) = f(tau + ell), extrapolated by 0 beyond grid.

    Parameters
    ----------
    f_vals   : kernel values on tau_grid
    tau_grid : 1-D increasing grid of tau values (tau >= 0)
    horizon  : GammaHorizon or DeltaHorizon instance
    lam_max  : upper truncation for lambda integration (Gamma case)
    n_lam    : number of quadrature points (Gamma case, trapezoidal backup)
    quad_tol : tolerance for scipy quad (Gamma case)

    Returns
    -------
    S_f : array of shape tau_grid.shape, S_nu f on tau_grid
    """
    tau_max = tau_grid[-1]

    def f_interp(tau_vals: np.ndarray) -> np.ndarray:
        """Interpolate f, return 0 for tau beyond grid."""
        out = np.interp(tau_vals, tau_grid, f_vals, left=0.0, right=0.0)
        return out

    if isinstance(horizon, DeltaHorizon):
        ell = horizon.ell
        return f_interp(tau_grid + ell)

    # Gamma horizon
    xi, beta = horizon.xi, horizon.beta
    S_f = np.zeros_like(tau_grid)
    prefactor = beta ** xi / gamma_fn(xi)

    for i, tau in enumerate(tau_grid):
        def integrand(lam: float) -> float:
            f_val = float(f_interp(np.array([tau + lam])))
            return f_val * lam ** (xi - 1) * np.exp(-beta * lam)

        val, _ = quad(integrand, 0.0, lam_max, limit=200, epsabs=quad_tol, epsrel=quad_tol)
        S_f[i] = prefactor * val

    return S_f


def apply_S_nu_vectorized(
    f_vals: np.ndarray,
    tau_grid: np.ndarray,
    horizon: GammaHorizon | DeltaHorizon,
    lam_grid: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Vectorised (trapezoidal) version of S_nu for speed in repeated calls.

    Uses a fixed lambda grid for trapezoidal integration (Gamma case).
    Less accurate than quad-based version but faster for Neumann series.
    """
    if isinstance(horizon, DeltaHorizon):
        ell = horizon.ell
        return np.interp(tau_grid + ell, tau_grid, f_vals, left=0.0, right=0.0)

    xi, beta = horizon.xi, horizon.beta
    if lam_grid is None:
        lam_grid = np.linspace(1e-6, 30.0, 400)

    prefactor = beta ** xi / gamma_fn(xi)
    weights = lam_grid ** (xi - 1) * np.exp(-beta * lam_grid)
    dlam = np.gradient(lam_grid)

    tau_plus_lam = tau_grid[:, None] + lam_grid[None, :]  # (N_tau, N_lam)
    tau_max = tau_grid[-1]
    in_grid = tau_plus_lam <= tau_max + (tau_grid[1] - tau_grid[0])
    f_shifted = np.where(
        in_grid,
        np.interp(tau_plus_lam.ravel(), tau_grid, f_vals).reshape(tau_plus_lam.shape),
        0.0,
    )
    S_f = prefactor * np.sum(f_shifted * weights[None, :] * dlam[None, :], axis=1)
    return S_f


# ─────────────────────────────────────────────────────────────────
#  D_nu operator
# ─────────────────────────────────────────────────────────────────

def apply_D_nu(
    f_vals: np.ndarray,
    tau_grid: np.ndarray,
    horizon: GammaHorizon | DeltaHorizon,
    **kwargs,
) -> np.ndarray:
    """
    Apply D_nu = S_nu - Id.

    D_nu f(tau) = S_nu f(tau) - f(tau)
    """
    return apply_S_nu_vectorized(f_vals, tau_grid, horizon, **kwargs) - f_vals


# ─────────────────────────────────────────────────────────────────
#  Convolution operator H: H f = G' * f
# ─────────────────────────────────────────────────────────────────

def apply_H(
    f_vals: np.ndarray,
    tau_grid: np.ndarray,
    G_prime_vals: np.ndarray,
) -> np.ndarray:
    """
    Apply the causal convolution H: H f(tau) = integral_0^tau G'(tau-s) f(s) ds.

    Uses FFT-based convolution on a uniform grid. Both f and G' must be
    sampled on the same uniform tau_grid starting at 0.

    Parameters
    ----------
    f_vals      : kernel values on tau_grid
    tau_grid    : uniform grid starting at 0
    G_prime_vals: values of G'(tau) on tau_grid

    Returns
    -------
    H_f : causal convolution of G' with f, on tau_grid
    """
    dt = tau_grid[1] - tau_grid[0]
    conv = fftconvolve(G_prime_vals, f_vals)[:len(tau_grid)] * dt
    return conv


def apply_I(
    f_vals: np.ndarray,
    tau_grid: np.ndarray,
    G_prime_vals: np.ndarray,
    G0: float,
) -> np.ndarray:
    """
    Apply the impact operator I: I f = G(0)*f + H*f.

    Parameters
    ----------
    f_vals      : kernel values on tau_grid
    tau_grid    : uniform grid
    G_prime_vals: G'(tau) on tau_grid
    G0          : G(0) instantaneous impact value

    Returns
    -------
    I_f : G0*f + H*f
    """
    return G0 * f_vals + apply_H(f_vals, tau_grid, G_prime_vals)


# ─────────────────────────────────────────────────────────────────
#  Q_c operator: Abel-type pseudoinverse
# ─────────────────────────────────────────────────────────────────

def apply_Q_c(
    h_vals: np.ndarray,
    tau_grid: np.ndarray,
    horizon: GammaHorizon | DeltaHorizon,
    c: float,
    max_terms: int = 100,
    tol: float = 1e-10,
    lam_grid: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Apply the Abel-type pseudoinverse Q_c.

    Q_c h = sum_{n>=0} c^n S_nu^n D_nu h

    Truncates the Neumann series when the increment sup-norm falls below tol.

    Parameters
    ----------
    h_vals   : values of h on tau_grid
    tau_grid : grid
    horizon  : horizon distribution
    c        : contraction parameter in [0,1)
    max_terms: maximum number of Neumann series terms
    tol      : convergence tolerance on increment sup-norm
    lam_grid : optional fixed lambda grid for vectorised S_nu

    Returns
    -------
    Q_c_h : array on tau_grid
    """
    assert 0.0 <= c < 1.0, f"c={c} must be in [0,1) for Q_c to be well-defined"

    # Start with D_nu h (n=0 term in the series is c^0 * S_nu^0 * D_nu h = D_nu h)
    D_h = apply_D_nu(h_vals, tau_grid, horizon, lam_grid=lam_grid)
    Q_h = D_h.copy()
    current = D_h.copy()

    for n in range(1, max_terms):
        current = c * apply_S_nu_vectorized(current, tau_grid, horizon, lam_grid=lam_grid)
        increment_norm = np.max(np.abs(current))
        Q_h = Q_h + current
        if increment_norm < tol:
            break

    return Q_h


def apply_Q_c_H(
    f_vals: np.ndarray,
    tau_grid: np.ndarray,
    horizon: GammaHorizon | DeltaHorizon,
    G_prime_vals: np.ndarray,
    G0: float,
    c: float,
    max_terms: int = 100,
    tol: float = 1e-10,
    lam_grid: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Apply the composite operator Q_c * H.

    Q_c H f = Q_c (H f)
    """
    H_f = apply_H(f_vals, tau_grid, G_prime_vals)
    return apply_Q_c(H_f, tau_grid, horizon, c, max_terms=max_terms, tol=tol, lam_grid=lam_grid)


# ─────────────────────────────────────────────────────────────────
#  Operator norm estimation
# ─────────────────────────────────────────────────────────────────

def estimate_operator_norm(
    operator_fn: Callable[[np.ndarray], np.ndarray],
    tau_grid: np.ndarray,
    n_test: int = 20,
    p: float = 0.0,
) -> float:
    """
    Estimate the operator norm ||A||_{B_p -> B_p} using random test functions.

    The weighted sup-norm is ||h||_p = sup_t (1+t)^p |h(t)|.

    Parameters
    ----------
    operator_fn : callable mapping array -> array on tau_grid
    tau_grid    : the grid
    n_test      : number of random test functions
    p           : power for weighted norm (0 = ordinary sup norm)

    Returns
    -------
    norm_estimate : estimated operator norm
    """
    weight = (1 + tau_grid) ** p
    norms = []
    rng = np.random.default_rng(42)

    for _ in range(n_test):
        # Unit-norm random test function with decay
        h = rng.standard_normal(len(tau_grid)) * np.exp(-0.5 * tau_grid)
        h_norm = np.max(np.abs(h * weight))
        if h_norm < 1e-15:
            continue
        h = h / h_norm  # normalise to unit weighted sup-norm

        Ah = operator_fn(h)
        Ah_norm = np.max(np.abs(Ah * weight))
        norms.append(Ah_norm)

    return float(np.max(norms)) if norms else 0.0


# ─────────────────────────────────────────────────────────────────
#  Discrete equilibrium operator
# ─────────────────────────────────────────────────────────────────

def build_equilibrium_matrix(
    tau_grid: np.ndarray,
    horizon: GammaHorizon | DeltaHorizon,
    G_prime_vals: np.ndarray,
    G0: float,
    alpha: float,
    lam_grid: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Build the matrix representation of (Id - alpha * D_nu * I) on tau_grid.

    For n grid points this returns an (n, n) matrix M such that M @ phi = b
    corresponds to the discretised equation.

    Parameters
    ----------
    tau_grid     : uniform grid of tau values
    horizon      : horizon distribution
    G_prime_vals : G'(tau) on tau_grid
    G0           : G(0)
    alpha        : feedback parameter in [0, 1]
    lam_grid     : optional lambda grid for S_nu

    Returns
    -------
    M : (n, n) matrix
    """
    n = len(tau_grid)
    M = np.eye(n)
    dt = tau_grid[1] - tau_grid[0]

    for j in range(n):
        e_j = np.zeros(n)
        e_j[j] = 1.0

        # I e_j = G0 * e_j + H e_j
        I_ej = apply_I(e_j, tau_grid, G_prime_vals, G0)

        # D_nu I e_j
        D_I_ej = apply_D_nu(I_ej, tau_grid, horizon, lam_grid=lam_grid)

        M[:, j] -= alpha * D_I_ej

    return M


def weighted_sup_norm(
    f_vals: np.ndarray,
    tau_grid: np.ndarray,
    p: float = 0.0,
) -> float:
    """Compute the weighted sup-norm ||f||_p = sup_t (1+t)^p |f(t)|."""
    weight = (1 + tau_grid) ** p
    return float(np.max(np.abs(f_vals * weight)))
