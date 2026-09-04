"""
Stochastic process simulation for Gaussian-Volterra models.

Implements:
- Brownian motion path generation
- Causal Volterra stochastic integrals: X_t = integral_0^t K(t-s) dB_s
- Monte-Carlo mean-square error estimation
"""

from __future__ import annotations

import numpy as np
from typing import Optional, Tuple


def simulate_brownian_motion(
    T: float,
    n_steps: int,
    n_paths: int = 1,
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simulate standard Brownian motion paths.

    Parameters
    ----------
    T       : time horizon
    n_steps : number of time steps
    n_paths : number of independent paths
    seed    : random seed

    Returns
    -------
    t_grid : time grid of shape (n_steps+1,)
    B      : Brownian paths of shape (n_paths, n_steps+1)
    """
    dt = T / n_steps
    rng = np.random.default_rng(seed)
    dB = rng.standard_normal((n_paths, n_steps)) * np.sqrt(dt)
    B = np.concatenate([np.zeros((n_paths, 1)), np.cumsum(dB, axis=1)], axis=1)
    t_grid = np.linspace(0.0, T, n_steps + 1)
    return t_grid, B


def volterra_stochastic_integral(
    kernel_vals: np.ndarray,
    dB: np.ndarray,
    dt: float,
) -> np.ndarray:
    """
    Compute the causal Volterra stochastic integral X_t = integral_0^t K(t-s) dB_s.

    For a single path, uses the discrete approximation:
        X_{t_i} ~ sum_{j<=i} K(t_i - t_j) * Delta B_j

    Parameters
    ----------
    kernel_vals : K values on a uniform tau-grid, shape (N,)
    dB          : Brownian increments of shape (n_paths, N) or (N,)
    dt          : time step

    Returns
    -------
    X : stochastic integral paths of shape (n_paths, N)
    """
    N = len(kernel_vals)
    if dB.ndim == 1:
        dB = dB[np.newaxis, :]

    n_paths = dB.shape[0]
    X = np.zeros((n_paths, N))

    # Vectorised convolution: for each path, X[i] = sum_{j<=i} K[i-j] * dB[j]
    from scipy.signal import fftconvolve
    for p in range(n_paths):
        conv = fftconvolve(kernel_vals, dB[p])[:N] * dt
        X[p] = conv

    return X


def compute_mean_square(X: np.ndarray) -> np.ndarray:
    """
    Compute mean-square E|X_t|^2 across Monte Carlo paths.

    Parameters
    ----------
    X : (n_paths, N) array of process values

    Returns
    -------
    ms : (N,) array of E|X_t|^2
    """
    return np.mean(X ** 2, axis=0)


def estimate_holder_exponent(
    process_vals: np.ndarray,
    t_grid: np.ndarray,
    h_values: Optional[np.ndarray] = None,
    n_paths: int = None,
) -> Tuple[float, float]:
    """
    Estimate the Hölder exponent via increment-variance scaling.

    Fits log E|V_{t+h} - V_t|^2 ~ 2*rho* * log(h) over multiple h values.

    Parameters
    ----------
    process_vals : (n_paths, N) array or (N,) single path
    t_grid       : time grid of length N
    h_values     : increments to use (default: geometric sequence)

    Returns
    -------
    rho_star : estimated Hölder exponent proxy
    r_squared: fit quality
    """
    if process_vals.ndim == 1:
        process_vals = process_vals[np.newaxis, :]

    dt = t_grid[1] - t_grid[0]
    N = process_vals.shape[1]

    if h_values is None:
        h_values = np.geomspace(dt, 0.1 * (t_grid[-1] - t_grid[0]), 15)

    log_h = np.log(h_values)
    log_var = []

    for h in h_values:
        lag = max(1, int(h / dt))
        if lag >= N:
            continue
        diffs = process_vals[:, lag:] - process_vals[:, :-lag]
        var_h = np.mean(diffs ** 2)
        log_var.append(np.log(max(var_h, 1e-300)))

    log_h = log_h[:len(log_var)]
    if len(log_h) < 2:
        return float("nan"), float("nan")

    # Linear regression on log-log
    coeffs = np.polyfit(log_h, log_var, 1)
    slope = coeffs[0]

    # Fit quality
    log_var_fit = np.polyval(coeffs, log_h)
    ss_res = np.sum((np.array(log_var) - log_var_fit) ** 2)
    ss_tot = np.sum((np.array(log_var) - np.mean(log_var)) ** 2)
    r2 = 1.0 - ss_res / (ss_tot + 1e-15)

    rho_star = slope / 2.0  # since E|dV|^2 ~ h^{2*rho*}
    return float(rho_star), float(r2)
