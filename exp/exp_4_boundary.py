"""
Experiment 4: Boundary scaling regime as alpha approaches 1.

Validates:
1. G_alpha(t) = G(t)/(1-alpha) with G(0)=1 satisfies G_alpha(0)*(1-alpha)=1 automatically
2. Rescaled kernels Phi_alpha = phi_alpha/(1-alpha) converge to Phi = -(Id+H)^{-1}*K
3. Price kernel K_alpha -> 0 as alpha -> 1
4. Optional: Monte Carlo E|X_t^alpha|^2 -> 0
"""

from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.linalg import solve as linalg_solve
from typing import Dict, Any

from src.operators import (
    GammaHorizon, apply_H, weighted_sup_norm,
)
from src.kernels import (
    ou_signal_kernel, ou_impact_kernel,
    make_uniform_grid, make_lambda_grid,
)
from src.equilibrium import (
    solve_equilibrium_direct, construct_selected_branch, compute_K_alpha,
)
from src.simulation import (
    simulate_brownian_motion, volterra_stochastic_integral, compute_mean_square,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def build_H_matrix(
    tau_grid: np.ndarray,
    Gp_vals: np.ndarray,
) -> np.ndarray:
    """
    Build the discrete (n×n) matrix representation of the H operator.

    H_f[i] = sum_{j<=i} G'(tau_i - tau_j) * f[j] * dt
    """
    n = len(tau_grid)
    dt = tau_grid[1] - tau_grid[0]
    H_mat = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1):
            H_mat[i, j] = Gp_vals[i - j] * dt
    return H_mat


def solve_limit_kernel(
    K_vals: np.ndarray,
    tau_grid: np.ndarray,
    Gp_vals_base: np.ndarray,
) -> np.ndarray:
    """
    Solve (Id + H_base) Phi = -K for the limiting kernel Phi = -(Id+H)^{-1}*K.

    Uses the lower-triangular structure of H for efficiency.
    """
    n = len(tau_grid)
    dt = tau_grid[1] - tau_grid[0]

    # Forward substitution: solve (Id + H)*Phi = -K
    # Phi[i] + sum_{j<i} Gp[i-j]*Phi[j]*dt + Gp[0]*Phi[i]*dt = -K[i]
    # Phi[i]*(1 + Gp[0]*dt) = -K[i] - sum_{j<i} Gp[i-j]*Phi[j]*dt
    Phi = np.zeros(n)
    diag_factor = 1.0 + Gp_vals_base[0] * dt

    for i in range(n):
        rhs = -K_vals[i]
        for j in range(i):
            rhs -= Gp_vals_base[i - j] * Phi[j] * dt
        Phi[i] = rhs / diag_factor

    return Phi


def run_exp_4() -> Dict[str, Any]:
    """
    Run experiment 4: boundary scaling regime alpha -> 1.

    Returns dict with convergence metrics.
    """
    print("=" * 70)
    print("EXP 4: Boundary Scaling Regime (alpha -> 1)")
    print("=" * 70)

    # ── Parameters ─────────────────────────────────────────────────────
    tau_max = 20.0
    n_tau = 600
    tau_grid = make_uniform_grid(tau_max, n_tau)
    lam_grid = make_lambda_grid(lam_max=20.0, n=200)

    gamma = 1.0
    Theta = 0.3
    kappa = 1.0
    xi, beta = 1.0, 1.0

    horizon = GammaHorizon(xi=xi, beta=beta)
    K_vals = ou_signal_kernel(tau_grid, gamma=gamma)

    # Base G with G(0) = 1
    G_base, Gp_base, G0_base = ou_impact_kernel(tau_grid, Theta=Theta, kappa=kappa)
    # Verify G0_base = 1
    assert abs(G0_base - 1.0) < 1e-12, f"Base G0 should be 1, got {G0_base}"

    # ── Compute limiting kernel Phi = -(Id + H_base)^{-1} K ────────────
    print(f"\nComputing limit Phi = -(Id+H)^{{-1}} K ...")
    Phi_limit = solve_limit_kernel(K_vals, tau_grid, Gp_base)
    print(f"  ||Phi_limit|| = {weighted_sup_norm(Phi_limit, tau_grid):.4f}")

    # ── Alpha sequence ──────────────────────────────────────────────────
    alpha_values = [0.7, 0.8, 0.9, 0.95, 0.975, 0.99]
    results: Dict[str, Any] = {"limit_Phi_norm": float(weighted_sup_norm(Phi_limit, tau_grid))}

    print(f"\n{'alpha':>7}  {'1-alpha':>8}  {'G_alpha(0)':>11}  "
          f"{'G_alpha(0)*(1-a)':>16}  {'||Phi_a-Phi||':>14}  {'||K_alpha||':>12}")
    print("-" * 80)

    Phi_alpha_norms = []
    K_alpha_norms = []
    one_minus_alphas = []

    for alpha in alpha_values:
        # Scaled impact kernel G_alpha(t) = G_base(t) / (1-alpha)
        scale = 1.0 / (1.0 - alpha)
        G_alpha_vals = G_base * scale
        Gp_alpha_vals = Gp_base * scale
        G0_alpha = G0_base * scale  # = 1/(1-alpha)

        # Verify cancellation identity
        cancel_check = G0_alpha * (1.0 - alpha)
        assert abs(cancel_check - 1.0) < 1e-10, \
            f"Cancellation identity failed: G_alpha(0)*(1-alpha)={cancel_check}"

        # Solve equilibrium with scaled G_alpha
        phi_alpha, resid = solve_equilibrium_direct(
            K_vals, tau_grid, horizon, Gp_alpha_vals, G0_alpha, alpha, lam_grid=lam_grid
        )

        # Rescaled kernel
        Phi_alpha = phi_alpha / (1.0 - alpha)

        # Price kernel K_alpha = K + I*phi_alpha
        K_alpha_vals = compute_K_alpha(K_vals, phi_alpha, tau_grid, Gp_alpha_vals, G0_alpha)

        # Convergence metrics
        Phi_diff = weighted_sup_norm(Phi_alpha - Phi_limit, tau_grid)
        Ka_norm = weighted_sup_norm(K_alpha_vals, tau_grid)

        results[alpha] = {
            "G0_alpha": G0_alpha,
            "cancel_check": cancel_check,
            "Phi_alpha_norm": float(weighted_sup_norm(Phi_alpha, tau_grid)),
            "Phi_diff_from_limit": Phi_diff,
            "K_alpha_norm": Ka_norm,
            "equilibrium_residual": resid,
        }

        Phi_alpha_norms.append(Phi_diff)
        K_alpha_norms.append(Ka_norm)
        one_minus_alphas.append(1.0 - alpha)

        print(f"{alpha:>7.4f}  {1-alpha:>8.4f}  {G0_alpha:>11.4f}  "
              f"{cancel_check:>16.10f}  {Phi_diff:>14.4e}  {Ka_norm:>12.4e}")

    # ── Monte Carlo (small-scale) ───────────────────────────────────────
    print("\n--- Monte Carlo: E|X_t^alpha|^2 ---")
    T = 10.0
    n_steps = 512
    n_mc = 100
    t_grid, B = simulate_brownian_motion(T, n_steps, n_paths=n_mc, seed=42)
    dt = T / n_steps
    dB = np.diff(B, axis=1)

    # Kernel grid must match time grid
    tau_mc = np.linspace(0.0, T, n_steps + 1)

    for alpha in [0.9, 0.99]:
        scale_mc = 1.0 / (1.0 - alpha)
        Gp_mc = Gp_base[:n_steps + 1] * scale_mc
        G0_mc = G0_base * scale_mc
        K_mc = ou_signal_kernel(tau_mc, gamma=gamma)

        phi_mc, _ = solve_equilibrium_direct(
            K_mc, tau_mc, horizon, Gp_mc, G0_mc, alpha,
            lam_grid=lam_grid
        )
        K_alpha_mc = compute_K_alpha(K_mc, phi_mc, tau_mc, Gp_mc, G0_mc)

        X_paths = volterra_stochastic_integral(K_alpha_mc, dB, dt)
        ms = compute_mean_square(X_paths)
        sup_ms = float(np.max(ms))
        print(f"  alpha={alpha:.3f}: sup_t E|X_t^alpha|^2 = {sup_ms:.4e}")
        results[alpha]["MC_sup_mean_square"] = sup_ms

    # ══════════════════════════════════════════════════════════════════════
    # Plots
    # ══════════════════════════════════════════════════════════════════════
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Left: Phi_alpha converging to Phi_limit
    ax = axes[0]
    tau_plt = tau_grid[:300]
    ax.plot(tau_plt, Phi_limit[:300], "k-", lw=2.5, label="Φ_limit = -(Id+H)⁻¹K", zorder=5)
    colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(alpha_values)))
    for i, alpha in enumerate(alpha_values[::2]):
        scale = 1.0 / (1.0 - alpha)
        _, Gp_a, G0_a = ou_impact_kernel.__class__ and (
            G_base * scale, Gp_base * scale, G0_base * scale
        )
        # Re-solve for clean plot
        Gp_a_plt = Gp_base * scale
        G0_a_plt = G0_base * scale
        phi_a_plt, _ = solve_equilibrium_direct(
            K_vals, tau_grid, horizon, Gp_a_plt, G0_a_plt, alpha, lam_grid=lam_grid
        )
        Phi_a_plt = phi_a_plt / (1.0 - alpha)
        ax.plot(tau_plt, Phi_a_plt[:300], "--", color=colors[i * 2],
                label=f"Φ_α (α={alpha})")
    ax.set_xlabel("τ")
    ax.set_title("Convergence of Φ_α → Φ_limit")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Middle: ||Phi_alpha - Phi|| vs (1-alpha) semilog
    ax = axes[1]
    ax.semilogy(one_minus_alphas, Phi_alpha_norms, "b-o", label="||Φ_α - Φ_limit||")
    ax.set_xlabel("1 - α")
    ax.set_ylabel("||Φ_α - Φ||  (log scale)")
    ax.set_title("Convergence Rate of Φ_α")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # Right: ||K_alpha|| -> 0
    ax = axes[2]
    ax.semilogy(one_minus_alphas, K_alpha_norms, "r-o", label="||K_α||")
    ax.set_xlabel("1 - α")
    ax.set_ylabel("||K_α||  (log scale)")
    ax.set_title("Vanishing Price Kernel ||K_α|| → 0")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "exp4_convergence.png"), dpi=150, bbox_inches="tight")
    plt.close()

    print(f"\nPlots saved to {RESULTS_DIR}/exp4_convergence.png")

    results["one_minus_alphas"] = one_minus_alphas
    results["Phi_alpha_norms"] = Phi_alpha_norms
    results["K_alpha_norms"] = K_alpha_norms
    return results


if __name__ == "__main__":
    run_exp_4()
