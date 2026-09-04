"""
Miscellaneous unit tests covering kernels, simulation, and experiment utilities.

Tests: kernel properties, resonance recursion, Hawkes identification,
       regularity exponent estimation, simulation utilities.
"""

from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest

from src.kernels import (
    ou_signal_kernel, rough_signal_kernel,
    ou_impact_kernel, constant_impact_kernel,
    cancellation_impact_kernel, ou_impact_kernel_scaled,
    compute_alpha_params, cancellation_coefficient,
    make_uniform_grid, make_log_uniform_grid, make_lambda_grid,
    ou_contraction_bound,
)
from src.simulation import (
    simulate_brownian_motion, volterra_stochastic_integral, compute_mean_square,
    estimate_holder_exponent,
)
from src.operators import GammaHorizon, DeltaHorizon, weighted_sup_norm


# ─── Kernel property tests ────────────────────────────────────────

def test_ou_signal_kernel_decay():
    """OU signal kernel should be strictly decreasing."""
    tau = make_uniform_grid(10.0, 100)
    K = ou_signal_kernel(tau, gamma=1.0)
    assert K[0] == pytest.approx(1.0), "K(0) = 1"
    assert np.all(np.diff(K) < 0), "OU kernel should be strictly decreasing"
    assert K[-1] < 0.01, "OU kernel should decay to near 0"


def test_ou_signal_kernel_formula():
    """K(t) = exp(-gamma*t) should match formula."""
    tau = np.array([0.0, 0.5, 1.0, 2.0])
    gamma = 2.0
    K = ou_signal_kernel(tau, gamma=gamma)
    expected = np.exp(-gamma * tau)
    np.testing.assert_allclose(K, expected, rtol=1e-10)


def test_rough_kernel_singularity():
    """Rough kernel should be larger at smaller tau (singular at 0)."""
    tau = make_log_uniform_grid(tau_min=1e-6, tau_switch=0.1, tau_max=5.0, n_log=50, n_lin=50)
    K = rough_signal_kernel(tau, H=0.2, mu=1.0)
    # K should be larger at smaller tau values (since a = H-0.5 < 0)
    assert K[0] > K[-1], "Rough kernel should be larger at small tau"
    # Should be positive (tau^a is positive for positive tau)
    assert np.all(K > 0), "Rough kernel should be positive"


def test_rough_kernel_exponent():
    """Rough kernel near zero should scale as tau^(H-0.5)."""
    tau = np.array([1e-3, 2e-3, 4e-3])
    H = 0.2
    a = H - 0.5
    K = rough_signal_kernel(tau, H=H, mu=0.01)  # very slow decay
    # log K / log tau should be approximately a
    log_tau = np.log(tau)
    log_K = np.log(K)
    slope = np.polyfit(log_tau, log_K, 1)[0]
    assert abs(slope - a) < 0.05, f"Expected slope {a:.3f}, got {slope:.3f}"


def test_ou_impact_kernel_G0():
    """OU impact kernel G(0) = 1."""
    tau = make_uniform_grid(10.0, 100)
    _, _, G0 = ou_impact_kernel(tau, Theta=0.3, kappa=1.0)
    assert abs(G0 - 1.0) < 1e-10


def test_ou_impact_kernel_decay():
    """G(t) -> (1-Theta) as t -> inf."""
    tau = make_uniform_grid(50.0, 500)
    Theta = 0.3
    G_vals, _, _ = ou_impact_kernel(tau, Theta=Theta, kappa=1.0)
    assert abs(G_vals[-1] - (1.0 - Theta)) < 0.01


def test_constant_impact_kernel():
    """Constant impact: G = c everywhere, G' = 0."""
    tau = make_uniform_grid(5.0, 50)
    c = 2.5
    G_vals, Gp_vals, G0 = constant_impact_kernel(tau, c=c)
    assert abs(G0 - c) < 1e-10
    np.testing.assert_allclose(G_vals, c, rtol=1e-10)
    np.testing.assert_allclose(Gp_vals, 0.0, atol=1e-12)


def test_cancellation_impact_kernel_condition():
    """Cancellation kernel should satisfy G(0)*(1-alpha)=1."""
    tau = make_uniform_grid(5.0, 50)
    for alpha in [0.2, 0.5, 0.75]:
        _, _, G0 = cancellation_impact_kernel(tau, alpha=alpha)
        assert abs(G0 * (1.0 - alpha) - 1.0) < 1e-10, \
            f"Cancellation condition failed for alpha={alpha}: G0*(1-alpha)={G0*(1-alpha)}"


# ─── Grid construction tests ──────────────────────────────────────

def test_make_uniform_grid():
    """Uniform grid should have n points in [0, tau_max]."""
    g = make_uniform_grid(10.0, 100)
    assert len(g) == 100
    assert g[0] == 0.0
    assert abs(g[-1] - 10.0) < 1e-10
    assert np.all(np.diff(g) > 0)


def test_make_log_uniform_grid():
    """Log-uniform grid: first part geometric, second part linear."""
    g = make_log_uniform_grid(tau_min=1e-4, tau_switch=1.0, tau_max=10.0, n_log=50, n_lin=50)
    assert g[0] == pytest.approx(1e-4, rel=1e-5)
    assert g[-1] == pytest.approx(10.0, rel=1e-5)
    assert np.all(np.diff(g) > 0), "Grid should be strictly increasing"


def test_make_lambda_grid():
    """Lambda grid should start near 0 and end at lam_max."""
    lam = make_lambda_grid(lam_max=20.0, n=200)
    assert len(lam) == 200
    assert lam[0] == pytest.approx(1e-6, rel=1e-3)
    assert abs(lam[-1] - 20.0) < 0.1


# ─── Alpha parameter tests ────────────────────────────────────────

def test_compute_alpha_params_formula():
    """c_alpha = alpha*G0/(1+alpha*G0), d_alpha = alpha/(1+alpha*G0)."""
    alpha, G0 = 0.6, 2.0
    denom = 1.0 + alpha * G0
    c_expected = alpha * G0 / denom
    d_expected = alpha / denom
    c_a, d_a = compute_alpha_params(alpha, G0)
    assert abs(c_a - c_expected) < 1e-12
    assert abs(d_a - d_expected) < 1e-12


def test_cancellation_coefficient_formula():
    """A = [1-(1-alpha)*G0]/[1+alpha*G0]."""
    alpha, G0 = 0.5, 1.5
    A_expected = (1.0 - (1.0 - alpha) * G0) / (1.0 + alpha * G0)
    A = cancellation_coefficient(alpha, G0)
    assert abs(A - A_expected) < 1e-12


def test_contraction_bound():
    """Contraction bound should be c_alpha * Theta."""
    alpha, G0, Theta = 0.5, 1.0, 0.3
    bound = ou_contraction_bound(Theta, alpha, G0)
    c_a, _ = compute_alpha_params(alpha, G0)
    expected = c_a * Theta
    assert abs(bound - expected) < 1e-12


# ─── Resonance recursion test ─────────────────────────────────────

def test_resonance_recursion():
    """f(tau+ell) = (1+1/(alpha*c)) * f(tau) for f = exp(kappa*tau)."""
    alpha, c, ell = 0.5, 1.0, 1.0
    kappa = (1.0 / ell) * np.log(1.0 + 1.0 / (alpha * c))
    tau = np.linspace(0, 5, 200)
    f = np.exp(kappa * tau)
    factor = 1.0 + 1.0 / (alpha * c)
    f_shifted = np.exp(kappa * (tau + ell))
    residual = np.max(np.abs(f_shifted - factor * f))
    assert residual < 1e-8, f"Resonance recursion residual: {residual:.2e}"


def test_resonance_kappa_positive():
    """kappa should be positive (ensures exponential growth)."""
    for alpha in [0.2, 0.5, 0.8]:
        for c in [0.5, 1.0, 2.0]:
            ell = 1.0
            kappa = (1.0 / ell) * np.log(1.0 + 1.0 / (alpha * c))
            assert kappa > 0, f"kappa should be positive for alpha={alpha}, c={c}"


def test_resonance_grows():
    """Homogeneous solution exp(kappa*tau) should grow, not decay."""
    alpha, c, ell = 0.5, 1.0, 1.0
    kappa = (1.0 / ell) * np.log(1.0 + 1.0 / (alpha * c))
    f_0 = np.exp(kappa * 0.0)
    f_5 = np.exp(kappa * 5.0)
    assert f_5 > f_0 * 2, "Resonance solution should grow significantly"


# ─── Hawkes identification tests ──────────────────────────────────

def test_hawkes_propagator_at_zero():
    """Xi(0) = eta*r/(1-eta) for exponential Hawkes kernel."""
    eta, r = 0.3, 2.0
    Xi_0 = eta * r / (1.0 - eta)
    assert Xi_0 == pytest.approx(0.3 * 2.0 / 0.7, rel=1e-10)


def test_hawkes_cancellation_condition():
    """G0*(1-alpha)=1 iff eta*r*(1-alpha)/(1-eta)=1."""
    alpha = 0.5
    eta = alpha  # ||h||_1 = alpha
    r = 1.0 / alpha  # cancellation requires r=1/alpha when eta=alpha
    G0 = eta * r / (1.0 - eta)
    A = cancellation_coefficient(alpha, G0)
    assert abs(A) < 1e-10, f"Cancellation should hold, got A={A:.2e}"


def test_hawkes_noncancellation():
    """When ||h||_1 != alpha and wrong r, cancellation should fail."""
    alpha = 0.5
    eta = 0.3  # != alpha
    r = 1.0
    G0 = eta * r / (1.0 - eta)
    A = cancellation_coefficient(alpha, G0)
    assert abs(A) > 1e-3, f"Non-cancellation: A should be nonzero, got {A:.4f}"


# ─── Simulation tests ─────────────────────────────────────────────

def test_simulate_brownian_motion_shape():
    """Brownian paths should have correct shape."""
    T, n_steps, n_paths = 5.0, 100, 10
    t_grid, B = simulate_brownian_motion(T, n_steps, n_paths=n_paths, seed=0)
    assert t_grid.shape == (n_steps + 1,)
    assert B.shape == (n_paths, n_steps + 1)


def test_simulate_brownian_motion_starts_zero():
    """Brownian paths should start at 0."""
    _, B = simulate_brownian_motion(1.0, 50, n_paths=5, seed=1)
    np.testing.assert_allclose(B[:, 0], 0.0, atol=1e-12)


def test_simulate_brownian_motion_variance():
    """E[B_t^2] ~ t with small Monte Carlo error."""
    T, n_steps, n_paths = 1.0, 100, 5000
    t_grid, B = simulate_brownian_motion(T, n_steps, n_paths=n_paths, seed=42)
    dt = T / n_steps
    # E[B_T^2] = T
    var_BT = np.mean(B[:, -1] ** 2)
    assert abs(var_BT - T) < 0.1, f"E[B_T^2] should be {T}, got {var_BT:.4f}"


def test_volterra_stochastic_integral_shape():
    """Volterra integral should produce output with same time steps."""
    n = 100
    kernel = np.exp(-np.linspace(0, 5, n))
    dB = np.random.default_rng(0).standard_normal((5, n)) * 0.1
    dt = 0.05
    X = volterra_stochastic_integral(kernel, dB, dt)
    assert X.shape == (5, n)


def test_volterra_integral_zero_kernel():
    """With K=0, stochastic integral should be 0."""
    n = 50
    kernel = np.zeros(n)
    dB = np.random.default_rng(1).standard_normal((3, n))
    X = volterra_stochastic_integral(kernel, dB, dt=0.01)
    np.testing.assert_allclose(X, 0.0, atol=1e-12)


def test_compute_mean_square():
    """Mean square should be nonneg and equal to sample mean of X^2."""
    X = np.array([[1.0, -2.0, 3.0], [0.0, 1.0, -1.0]])
    ms = compute_mean_square(X)
    expected = np.mean(X ** 2, axis=0)
    np.testing.assert_allclose(ms, expected, atol=1e-12)


def test_holder_exponent_brownian():
    """Holder exponent of Brownian motion should be approximately 0.5."""
    T, n_steps, n_paths = 10.0, 2048, 500
    t_grid, B = simulate_brownian_motion(T, n_steps, n_paths=n_paths, seed=99)
    rho, r2 = estimate_holder_exponent(B, t_grid)
    # Expect around 0.5 with some tolerance
    assert abs(rho - 0.5) < 0.15, f"Brownian Holder exponent should be ~0.5, got {rho:.3f}"


# ─── Mathematical property tests ──────────────────────────────────

def test_decomposition_coefficient_range():
    """A(alpha, G0) should be in (-inf, 1) for physical G0 > 0, alpha in (0,1)."""
    for alpha in [0.1, 0.5, 0.9]:
        for G0 in [0.5, 1.0, 2.0, 5.0]:
            A = cancellation_coefficient(alpha, G0)
            assert A < 1.0, f"A should be < 1, got {A}"


def test_c_alpha_increasing_in_alpha():
    """c_alpha should increase with alpha for fixed G0."""
    G0 = 1.5
    c_prev = -1
    for alpha in [0.1, 0.3, 0.5, 0.7, 0.9]:
        c_a, _ = compute_alpha_params(alpha, G0)
        assert c_a > c_prev, f"c_alpha should increase with alpha"
        c_prev = c_a


def test_d_alpha_increasing_in_alpha():
    """d_alpha should increase with alpha for fixed G0."""
    G0 = 1.0
    d_prev = -1
    for alpha in [0.1, 0.3, 0.5, 0.7, 0.9]:
        _, d_a = compute_alpha_params(alpha, G0)
        assert d_a > d_prev
        d_prev = d_a
