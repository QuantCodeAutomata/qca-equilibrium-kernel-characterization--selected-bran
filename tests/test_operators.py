"""
Unit tests for src/operators.py.

Tests core operators: S_nu, D_nu, H, I, Q_c, weighted_sup_norm.
"""

from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest

from src.operators import (
    GammaHorizon, DeltaHorizon,
    apply_S_nu_vectorized, apply_D_nu,
    apply_H, apply_I, apply_Q_c,
    weighted_sup_norm,
)
from src.kernels import make_uniform_grid, make_lambda_grid


# ─── fixtures ─────────────────────────────────────────────────────
TAU_GRID = make_uniform_grid(10.0, 200)
LAM_GRID = make_lambda_grid(lam_max=15.0, n=200)
HORIZON_GAMMA = GammaHorizon(xi=1.0, beta=1.0)
HORIZON_DELTA = DeltaHorizon(ell=1.0)


# ─── S_nu tests ───────────────────────────────────────────────────

def test_S_nu_gamma_constant():
    """S_nu applied to constant f=1 should return 1 (Gamma mass = 1)."""
    f = np.ones_like(TAU_GRID)
    S_f = apply_S_nu_vectorized(f, TAU_GRID, HORIZON_GAMMA, lam_grid=LAM_GRID)
    # Near the start of the grid, S_nu*1 ~ 1; at large tau, f=0 extrapolated so S_f < 1
    assert S_f[0] > 0.9, f"S_nu(1) at tau=0 should be near 1, got {S_f[0]:.4f}"
    assert np.all(S_f >= 0), "S_nu should be nonnegative"


def test_S_nu_delta_shift():
    """For DeltaHorizon(ell), S_nu f(tau) = f(tau+ell)."""
    ell = 1.0
    horizon = DeltaHorizon(ell=ell)
    f = np.exp(-TAU_GRID)  # simple decaying function
    S_f = apply_S_nu_vectorized(f, TAU_GRID, horizon, lam_grid=LAM_GRID)
    # S_nu f(tau) should equal f(tau+ell)
    expected = np.interp(TAU_GRID + ell, TAU_GRID, f, left=0.0, right=0.0)
    np.testing.assert_allclose(S_f, expected, atol=1e-10,
                               err_msg="DeltaHorizon S_nu should shift f by ell")


def test_S_nu_gamma_exp():
    """S_nu of exp(-beta*tau) under Gamma(1,beta) equals exp(-beta*tau)/2 * ... check sign."""
    # Just check that S_nu of a decaying function is also positive and smaller
    f = np.exp(-TAU_GRID)
    S_f = apply_S_nu_vectorized(f, TAU_GRID, HORIZON_GAMMA, lam_grid=LAM_GRID)
    assert np.all(S_f >= -1e-10), "S_nu should be nonneg for nonneg f"
    assert S_f[0] < f[0] + 1e-6, "S_nu f(0) <= f(0) + eps for decaying f"


def test_S_nu_linearity():
    """S_nu is linear: S_nu(a*f + b*g) = a*S_nu*f + b*S_nu*g."""
    f = np.exp(-TAU_GRID)
    g = np.exp(-2.0 * TAU_GRID)
    a, b = 3.0, -1.5
    S_f = apply_S_nu_vectorized(f, TAU_GRID, HORIZON_GAMMA, lam_grid=LAM_GRID)
    S_g = apply_S_nu_vectorized(g, TAU_GRID, HORIZON_GAMMA, lam_grid=LAM_GRID)
    S_fg = apply_S_nu_vectorized(a * f + b * g, TAU_GRID, HORIZON_GAMMA, lam_grid=LAM_GRID)
    np.testing.assert_allclose(S_fg, a * S_f + b * S_g, atol=1e-10)


# ─── D_nu tests ───────────────────────────────────────────────────

def test_D_nu_delta_basic():
    """D_nu for DeltaHorizon should equal f(tau+ell) - f(tau)."""
    ell = 1.0
    horizon = DeltaHorizon(ell=ell)
    f = np.exp(-TAU_GRID)
    D_f = apply_D_nu(f, TAU_GRID, horizon, lam_grid=LAM_GRID)
    expected = np.interp(TAU_GRID + ell, TAU_GRID, f, left=0.0, right=0.0) - f
    np.testing.assert_allclose(D_f, expected, atol=1e-10)


def test_D_nu_zero_for_constant():
    """D_nu applied to constant f returns approximately 0 far from boundary."""
    # f = 1 everywhere; D_nu 1 = S_nu 1 - 1 ≈ 0 near the start (where S_nu 1 ≈ 1)
    f = np.ones_like(TAU_GRID)
    D_f = apply_D_nu(f, TAU_GRID, HORIZON_GAMMA, lam_grid=LAM_GRID)
    # Only check middle of grid where boundary effects are minimal
    mid = len(TAU_GRID) // 4
    assert abs(D_f[mid]) < 0.2, f"D_nu(1) near mid-grid should be small, got {D_f[mid]:.4f}"


# ─── H tests ──────────────────────────────────────────────────────

def test_apply_H_zero_G_prime():
    """H f = 0 when G'(tau) = 0 (instantaneous impact)."""
    f = np.exp(-TAU_GRID)
    Gp = np.zeros_like(TAU_GRID)
    H_f = apply_H(f, TAU_GRID, Gp)
    np.testing.assert_allclose(H_f, 0.0, atol=1e-12)


def test_apply_H_positive_for_negative_Gp():
    """H f should be negative when G'(tau) < 0 and f > 0 (OU impact)."""
    f = np.exp(-TAU_GRID)
    # G'(t) = -kappa * exp(-kappa*t) < 0
    Gp = -1.0 * np.exp(-TAU_GRID)
    H_f = apply_H(f, TAU_GRID, Gp)
    # Convolution of negative G' with positive f is negative (beyond tau=0)
    assert np.any(H_f < 0), "H f should have negative values when G' < 0 and f > 0"


def test_apply_H_causal():
    """
    H f(tau=0) should equal 0 for a causal convolution.

    The FFT rectangle-rule approximation gives H_f[0] ≈ G'(0)*f(0)*dt,
    an O(dt) discretization artefact (the exact integral ∫₀^0 = 0).
    We verify the value is bounded by 2*dt*|G'[0]|*|f[0]|, confirming
    causality is respected up to the grid-spacing error.
    """
    f = np.exp(-TAU_GRID)
    Gp = -np.exp(-TAU_GRID)
    H_f = apply_H(f, TAU_GRID, Gp)
    dt = TAU_GRID[1] - TAU_GRID[0]
    tol = 2.0 * dt * abs(Gp[0]) * abs(f[0])
    assert abs(H_f[0]) <= tol, (
        f"H f at tau=0 should be O(dt)={dt:.2e}, got {H_f[0]:.2e}"
    )


# ─── I tests ──────────────────────────────────────────────────────

def test_apply_I_instantaneous():
    """I f = G0 * f when G' = 0."""
    G0 = 2.5
    f = np.exp(-TAU_GRID)
    Gp = np.zeros_like(TAU_GRID)
    I_f = apply_I(f, TAU_GRID, Gp, G0)
    np.testing.assert_allclose(I_f, G0 * f, atol=1e-12,
                               err_msg="I f = G0*f when G'=0")


def test_apply_I_transient():
    """I f = G0 * f + H f; check that transient adds correctly."""
    G0 = 1.0
    f = np.exp(-TAU_GRID)
    kappa = 1.0
    Gp = -0.3 * kappa * np.exp(-kappa * TAU_GRID)
    I_f = apply_I(f, TAU_GRID, Gp, G0)
    H_f = apply_H(f, TAU_GRID, Gp)
    np.testing.assert_allclose(I_f, G0 * f + H_f, atol=1e-12)


# ─── Q_c tests ────────────────────────────────────────────────────

def test_Q_c_identity():
    """Verify (Id - c * S_nu) Q_c h = D_nu h on a test function."""
    c = 0.4
    h = np.exp(-TAU_GRID)
    Q_h = apply_Q_c(h, TAU_GRID, HORIZON_GAMMA, c, max_terms=80, tol=1e-11, lam_grid=LAM_GRID)
    S_Q_h = apply_S_nu_vectorized(Q_h, TAU_GRID, HORIZON_GAMMA, lam_grid=LAM_GRID)
    D_h = apply_D_nu(h, TAU_GRID, HORIZON_GAMMA, lam_grid=LAM_GRID)
    residual = (Q_h - c * S_Q_h) - D_h
    assert np.max(np.abs(residual)) < 0.05, \
        f"Q_c identity residual too large: {np.max(np.abs(residual)):.2e}"


def test_Q_c_zero_input():
    """Q_c applied to f=0 should return 0."""
    h = np.zeros_like(TAU_GRID)
    Q_h = apply_Q_c(h, TAU_GRID, HORIZON_GAMMA, 0.4, lam_grid=LAM_GRID)
    np.testing.assert_allclose(Q_h, 0.0, atol=1e-12)


def test_Q_c_delta_horizon():
    """Q_c should work with DeltaHorizon."""
    ell = 1.0
    horizon = DeltaHorizon(ell=ell)
    c = 0.4
    h = np.exp(-TAU_GRID)
    Q_h = apply_Q_c(h, TAU_GRID, horizon, c, max_terms=80, tol=1e-11)
    assert Q_h.shape == TAU_GRID.shape
    assert np.all(np.isfinite(Q_h))


def test_Q_c_invalid_c():
    """Q_c should raise for c >= 1."""
    with pytest.raises(AssertionError):
        apply_Q_c(np.ones(10), np.linspace(0, 1, 10), HORIZON_GAMMA, c=1.0)


# ─── weighted_sup_norm tests ──────────────────────────────────────

def test_weighted_sup_norm_constant():
    """||c||_0 = |c| for constant function."""
    f = 3.5 * np.ones_like(TAU_GRID)
    assert abs(weighted_sup_norm(f, TAU_GRID, p=0) - 3.5) < 1e-10


def test_weighted_sup_norm_decaying():
    """||exp(-t)||_0 = 1 (maximum at t=0)."""
    f = np.exp(-TAU_GRID)
    norm = weighted_sup_norm(f, TAU_GRID, p=0)
    assert abs(norm - 1.0) < 1e-4


def test_weighted_sup_norm_p_positive():
    """For p>0, (1+t)^p * f can exceed ||f||_0."""
    f = np.exp(-0.3 * TAU_GRID)  # slow decay
    n0 = weighted_sup_norm(f, TAU_GRID, p=0)
    n1 = weighted_sup_norm(f, TAU_GRID, p=1)
    assert n1 >= n0, "p>0 weight should inflate the norm for slowly decaying functions"


def test_weighted_sup_norm_zero():
    """Norm of zero function is 0."""
    f = np.zeros_like(TAU_GRID)
    assert weighted_sup_norm(f, TAU_GRID) == 0.0
