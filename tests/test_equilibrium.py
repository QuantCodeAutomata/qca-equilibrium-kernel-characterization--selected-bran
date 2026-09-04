"""
Unit tests for src/equilibrium.py.

Tests: direct solver, branch construction, residuals, aggregation identity.
"""

from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest

from src.operators import GammaHorizon, DeltaHorizon, apply_I, apply_D_nu, weighted_sup_norm
from src.kernels import (
    ou_signal_kernel, ou_impact_kernel, constant_impact_kernel,
    cancellation_impact_kernel, compute_alpha_params, cancellation_coefficient,
    make_uniform_grid, make_lambda_grid,
)
from src.equilibrium import (
    solve_equilibrium_direct, construct_selected_branch,
    compute_equilibrium_residual, compute_K_alpha,
    verify_Q_c_identity, verify_aggregation_identity_deterministic,
)


# ─── Small grids for speed ────────────────────────────────────────
TAU_GRID = make_uniform_grid(10.0, 300)
LAM_GRID = make_lambda_grid(lam_max=15.0, n=150)
HORIZON = GammaHorizon(xi=1.0, beta=1.0)


def _make_base_model(alpha: float = 0.5, Theta: float = 0.3, kappa: float = 1.0):
    """Return K, G, Gp, G0 for OU benchmark."""
    K = ou_signal_kernel(TAU_GRID, gamma=1.0)
    G, Gp, G0 = ou_impact_kernel(TAU_GRID, Theta=Theta, kappa=kappa)
    return K, G, Gp, G0


# ─── alpha=0 benchmark ────────────────────────────────────────────

def test_alpha_zero_benchmark():
    """For alpha=0, the equilibrium equation gives phi_0 = D_nu K."""
    K, G, Gp, G0 = _make_base_model(alpha=0.0)
    phi, res = solve_equilibrium_direct(K, TAU_GRID, HORIZON, Gp, G0, alpha=0.0, lam_grid=LAM_GRID)
    D_K = apply_D_nu(K, TAU_GRID, HORIZON, lam_grid=LAM_GRID)
    diff = weighted_sup_norm(phi - D_K, TAU_GRID)
    assert diff < 1e-10, f"alpha=0 benchmark: phi should equal D_nu K, diff={diff:.2e}"
    assert res < 1e-12, f"alpha=0 residual should be 0, got {res:.2e}"


# ─── Direct vs branch agreement ───────────────────────────────────

def test_direct_vs_branch_agree():
    """Direct solve and branch construction should give the same phi."""
    K, G, Gp, G0 = _make_base_model(alpha=0.5)
    phi_dir, _ = solve_equilibrium_direct(K, TAU_GRID, HORIZON, Gp, G0, alpha=0.5, lam_grid=LAM_GRID)
    phi_bch, c_a, d_a, _ = construct_selected_branch(
        K, TAU_GRID, HORIZON, Gp, G0, alpha=0.5, max_terms=60, tol=1e-11, lam_grid=LAM_GRID
    )
    diff = weighted_sup_norm(phi_dir - phi_bch, TAU_GRID)
    assert diff < 0.05, f"Direct vs branch diff too large: {diff:.2e}"


# ─── Equilibrium residual ─────────────────────────────────────────

def test_equilibrium_residual_direct_small():
    """Equilibrium residual for the direct solve should be near machine precision."""
    K, G, Gp, G0 = _make_base_model(alpha=0.5)
    phi, residual = solve_equilibrium_direct(K, TAU_GRID, HORIZON, Gp, G0, alpha=0.5, lam_grid=LAM_GRID)
    assert residual < 1e-8, f"Direct solve residual too large: {residual:.2e}"


def test_equilibrium_residual_branch_small():
    """Equilibrium residual for the branch solution should be small."""
    K, G, Gp, G0 = _make_base_model(alpha=0.5)
    phi, *_ = construct_selected_branch(
        K, TAU_GRID, HORIZON, Gp, G0, alpha=0.5, max_terms=60, tol=1e-11, lam_grid=LAM_GRID
    )
    res_arr = compute_equilibrium_residual(phi, K, TAU_GRID, HORIZON, Gp, G0, alpha=0.5, lam_grid=LAM_GRID)
    assert np.max(np.abs(res_arr)) < 0.05, \
        f"Branch residual too large: {np.max(np.abs(res_arr)):.2e}"


# ─── Aggregation identity ─────────────────────────────────────────

def test_aggregation_identity():
    """D_nu(K + alpha*I*phi) = phi should hold deterministically."""
    K, G, Gp, G0 = _make_base_model(alpha=0.5)
    phi, _ = solve_equilibrium_direct(K, TAU_GRID, HORIZON, Gp, G0, alpha=0.5, lam_grid=LAM_GRID)
    agg_err = verify_aggregation_identity_deterministic(
        K, phi, TAU_GRID, HORIZON, Gp, G0, alpha=0.5, lam_grid=LAM_GRID
    )
    assert agg_err < 0.05, f"Aggregation identity error too large: {agg_err:.2e}"


# ─── Contraction parameters ───────────────────────────────────────

def test_contraction_params_range():
    """c_alpha and d_alpha should be in (0,1) for alpha, G0 > 0."""
    for alpha in [0.1, 0.5, 0.9]:
        G0 = 1.5
        c_a, d_a = compute_alpha_params(alpha, G0)
        assert 0 < c_a < 1.0, f"c_alpha={c_a} out of range for alpha={alpha}"
        assert 0 < d_a < 1.0, f"d_alpha={d_a} out of range for alpha={alpha}"


def test_contraction_params_alpha_zero():
    """For alpha=0: c_alpha=0, d_alpha=0."""
    c_a, d_a = compute_alpha_params(0.0, 1.0)
    assert abs(c_a) < 1e-14
    assert abs(d_a) < 1e-14


# ─── K_alpha computation ──────────────────────────────────────────

def test_K_alpha_formula():
    """K_alpha = K + I*phi should hold."""
    K, G, Gp, G0 = _make_base_model(alpha=0.5)
    phi, _ = solve_equilibrium_direct(K, TAU_GRID, HORIZON, Gp, G0, alpha=0.5, lam_grid=LAM_GRID)
    K_alpha = compute_K_alpha(K, phi, TAU_GRID, Gp, G0)
    I_phi = apply_I(phi, TAU_GRID, Gp, G0)
    expected = K + I_phi
    np.testing.assert_allclose(K_alpha, expected, atol=1e-12)


def test_K_alpha_alpha_zero():
    """For alpha=0: phi=D_nu K and K_alpha = K + I*D_nu*K."""
    K, G, Gp, G0 = _make_base_model(alpha=0.0)
    phi, _ = solve_equilibrium_direct(K, TAU_GRID, HORIZON, Gp, G0, alpha=0.0, lam_grid=LAM_GRID)
    K_alpha = compute_K_alpha(K, phi, TAU_GRID, Gp, G0)
    assert K_alpha.shape == TAU_GRID.shape
    assert np.all(np.isfinite(K_alpha))


# ─── Instantaneous impact case ────────────────────────────────────

def test_instantaneous_impact():
    """G' = 0 case: branch and direct should still agree."""
    K = ou_signal_kernel(TAU_GRID, gamma=1.0)
    _, Gp_inst, G0_inst = constant_impact_kernel(TAU_GRID, c=1.0)
    phi_dir, _ = solve_equilibrium_direct(K, TAU_GRID, HORIZON, Gp_inst, G0_inst, 0.5, lam_grid=LAM_GRID)
    phi_bch, *_ = construct_selected_branch(K, TAU_GRID, HORIZON, Gp_inst, G0_inst, 0.5,
                                             max_terms=60, tol=1e-11, lam_grid=LAM_GRID)
    diff = weighted_sup_norm(phi_dir - phi_bch, TAU_GRID)
    assert diff < 0.05, f"Instantaneous impact dir vs branch diff: {diff:.2e}"


# ─── Multiple alpha values ────────────────────────────────────────

@pytest.mark.parametrize("alpha", [0.0, 0.25, 0.5, 0.75])
def test_equilibrium_residual_parametrized(alpha: float):
    """Equilibrium residual should be small for all tested alpha values."""
    K, G, Gp, G0 = _make_base_model(alpha=alpha)
    phi, residual = solve_equilibrium_direct(K, TAU_GRID, HORIZON, Gp, G0, alpha=alpha, lam_grid=LAM_GRID)
    assert np.all(np.isfinite(phi)), f"phi has non-finite values for alpha={alpha}"
    assert residual < 1e-8, f"Residual too large for alpha={alpha}: {residual:.2e}"


# ─── Q_c identity ─────────────────────────────────────────────────

def test_verify_Q_c_identity():
    """Q_c identity residual should be small."""
    K = ou_signal_kernel(TAU_GRID, gamma=1.0)
    c = 0.4
    err = verify_Q_c_identity(K, TAU_GRID, HORIZON, c, lam_grid=LAM_GRID, tol=1e-11)
    assert err < 0.1, f"Q_c identity error too large: {err:.2e}"


# ─── Cancellation coefficient ─────────────────────────────────────

def test_cancellation_coefficient_zero():
    """A(alpha, 1/(1-alpha)) = 0 exactly."""
    for alpha in [0.25, 0.5, 0.75]:
        G0 = 1.0 / (1.0 - alpha)
        A = cancellation_coefficient(alpha, G0)
        assert abs(A) < 1e-12, f"A should be 0 for cancellation, got {A:.2e}"


def test_cancellation_coefficient_nonzero():
    """A(0.5, 1.0) should be nonzero (G0 != 1/(1-0.5) = 2)."""
    A = cancellation_coefficient(0.5, 1.0)
    assert abs(A) > 0.01, f"A should be nonzero, got {A:.4f}"


# ─── Edge cases ───────────────────────────────────────────────────

def test_constant_K_zero():
    """K=0 should give phi=0 for direct solve."""
    K = np.zeros_like(TAU_GRID)
    _, Gp, G0 = ou_impact_kernel(TAU_GRID)
    phi, _ = solve_equilibrium_direct(K, TAU_GRID, HORIZON, Gp, G0, alpha=0.5, lam_grid=LAM_GRID)
    norm = np.max(np.abs(phi))
    assert norm < 1e-10, f"K=0 should give phi=0, got ||phi||={norm:.2e}"


def test_single_point_grid():
    """Should handle minimal grid without crashing."""
    tau = np.array([0.0, 0.1, 0.2])
    K = np.exp(-tau)
    _, Gp, G0 = ou_impact_kernel(tau)
    lam = np.linspace(1e-3, 5.0, 20)
    horizon = GammaHorizon(xi=1.0, beta=1.0)
    phi, _ = solve_equilibrium_direct(K, tau, horizon, Gp, G0, alpha=0.3, lam_grid=lam)
    assert phi.shape == tau.shape
