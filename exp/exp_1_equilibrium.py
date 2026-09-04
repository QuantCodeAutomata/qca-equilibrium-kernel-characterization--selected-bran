"""
Experiment 1: Equilibrium kernel characterization, selected branch uniqueness,
and aggregation identity in Gaussian-Volterra equilibrium.

Validates:
1. (Id - alpha*D_nu*I) phi_alpha = D_nu*K equilibrium equation
2. Selected branch construction via Q_c and Neumann series
3. Direct solve vs branch solution agreement
4. Aggregation identity D_nu(K + alpha*I*phi) = phi
5. Contraction diagnostics
"""

from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from typing import Dict, Any

from src.operators import (
    GammaHorizon, DeltaHorizon,
    apply_D_nu, apply_I, apply_Q_c,
    weighted_sup_norm, estimate_operator_norm,
)
from src.kernels import (
    ou_signal_kernel, ou_impact_kernel, constant_impact_kernel,
    make_uniform_grid, make_lambda_grid,
    compute_alpha_params, cancellation_coefficient,
    ou_contraction_bound,
)
from src.equilibrium import (
    solve_equilibrium_direct, construct_selected_branch,
    compute_equilibrium_residual, compute_K_alpha,
    verify_Q_c_identity, verify_aggregation_identity_deterministic,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def run_exp_1() -> Dict[str, Any]:
    """
    Run experiment 1: equilibrium characterization.

    Returns dict with all metrics.
    """
    print("=" * 70)
    print("EXP 1: Equilibrium Kernel Characterization")
    print("=" * 70)

    # ── Grid setup ─────────────────────────────────────────────────────────
    tau_max = 20.0
    n_tau = 800
    tau_grid = make_uniform_grid(tau_max, n_tau)
    lam_grid = make_lambda_grid(lam_max=20.0, n=300)

    # ── Model parameters ──────────────────────────────────────────────────
    gamma = 1.0          # OU signal decay
    Theta = 0.3          # Transient impact fraction
    kappa = 1.0          # Impact decay
    xi, beta = 1.0, 1.0  # Gamma horizon parameters

    horizon = GammaHorizon(xi=xi, beta=beta)
    K_vals = ou_signal_kernel(tau_grid, gamma=gamma)
    G_vals, Gp_vals, G0 = ou_impact_kernel(tau_grid, Theta=Theta, kappa=kappa)

    alpha_values = [0.0, 0.25, 0.5, 0.75, 0.9]

    results: Dict[str, Any] = {
        "transient": {},
        "instantaneous": {},
    }

    # ══════════════════════════════════════════════════════════════════════
    # A) Transient impact case
    # ══════════════════════════════════════════════════════════════════════
    print("\n--- TRANSIENT IMPACT (OU benchmark) ---")
    print(f"K = exp(-{gamma}*t),  G = 1-{Theta}+{Theta}*exp(-{kappa}*t),  G(0)={G0}")
    print(f"Gamma horizon: xi={xi}, beta={beta}")
    print()
    header = f"{'alpha':>6}  {'c_alpha':>8}  {'d_alpha':>8}  {'contr_bnd':>10}  "
    header += f"{'resid_dir':>10}  {'resid_bch':>10}  {'dir_bch_diff':>12}  {'agg_err':>10}"
    print(header)
    print("-" * len(header))

    phi_all = {}
    for alpha in alpha_values:
        c_alpha, d_alpha = compute_alpha_params(alpha, G0)
        contr_bnd = ou_contraction_bound(Theta, alpha, G0)

        # Direct solve
        phi_dir, resid_dir = solve_equilibrium_direct(
            K_vals, tau_grid, horizon, Gp_vals, G0, alpha, lam_grid=lam_grid
        )

        # Branch construction
        phi_bch, c_a, d_a, diag = construct_selected_branch(
            K_vals, tau_grid, horizon, Gp_vals, G0, alpha,
            max_terms=60, tol=1e-11, lam_grid=lam_grid
        )

        # Equilibrium residual of branch solution
        resid_bch_arr = compute_equilibrium_residual(
            phi_bch, K_vals, tau_grid, horizon, Gp_vals, G0, alpha, lam_grid=lam_grid
        )
        resid_bch = float(np.max(np.abs(resid_bch_arr)))

        # Direct vs branch difference
        diff_db = weighted_sup_norm(phi_dir - phi_bch, tau_grid)

        # Aggregation identity
        agg_err = verify_aggregation_identity_deterministic(
            K_vals, phi_dir, tau_grid, horizon, Gp_vals, G0, alpha, lam_grid=lam_grid
        )

        phi_all[alpha] = phi_dir

        results["transient"][alpha] = {
            "c_alpha": c_alpha, "d_alpha": d_alpha,
            "contraction_bound": contr_bnd,
            "residual_direct": resid_dir,
            "residual_branch": resid_bch,
            "direct_vs_branch": diff_db,
            "aggregation_error": agg_err,
        }

        row = f"{alpha:>6.2f}  {c_alpha:>8.4f}  {d_alpha:>8.4f}  {contr_bnd:>10.4f}  "
        row += f"{resid_dir:>10.2e}  {resid_bch:>10.2e}  {diff_db:>12.2e}  {agg_err:>10.2e}"
        print(row)

    # ── Alpha=0 benchmark check ─────────────────────────────────────────
    phi_0 = phi_all[0.0]
    D_K = apply_D_nu(K_vals, tau_grid, horizon, lam_grid=lam_grid)
    benchmark_err = float(np.max(np.abs(phi_0 - D_K)))
    print(f"\nalpha=0 benchmark error ||phi_0 - D_nu*K|| = {benchmark_err:.2e}")
    results["transient"]["alpha_0_benchmark"] = benchmark_err

    # ── Q_c identity check ─────────────────────────────────────────────
    alpha_test = 0.5
    c_alpha_test, _ = compute_alpha_params(alpha_test, G0)
    qc_err = verify_Q_c_identity(K_vals, tau_grid, horizon, c_alpha_test, lam_grid=lam_grid)
    print(f"Q_c identity residual (alpha={alpha_test}): {qc_err:.2e}")
    results["transient"]["Q_c_identity"] = qc_err

    # ══════════════════════════════════════════════════════════════════════
    # B) Instantaneous impact case (Theta=0, G=constant=1)
    # ══════════════════════════════════════════════════════════════════════
    print("\n--- INSTANTANEOUS IMPACT (G'=0, G(0)=1) ---")
    G_inst, Gp_inst, G0_inst = constant_impact_kernel(tau_grid, c=1.0)

    for alpha in alpha_values:
        phi_dir_i, resid_dir_i = solve_equilibrium_direct(
            K_vals, tau_grid, horizon, Gp_inst, G0_inst, alpha, lam_grid=lam_grid
        )
        phi_bch_i, *_ = construct_selected_branch(
            K_vals, tau_grid, horizon, Gp_inst, G0_inst, alpha,
            max_terms=60, tol=1e-11, lam_grid=lam_grid
        )
        diff_i = weighted_sup_norm(phi_dir_i - phi_bch_i, tau_grid)
        results["instantaneous"][alpha] = {
            "residual_direct": resid_dir_i,
            "direct_vs_branch": diff_i,
        }
        print(f"  alpha={alpha:.2f}: resid_dir={resid_dir_i:.2e}, dir_bch_diff={diff_i:.2e}")

    # ══════════════════════════════════════════════════════════════════════
    # Plots
    # ══════════════════════════════════════════════════════════════════════
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    ax.plot(tau_grid, K_vals, "k--", lw=1.5, label="K (signal)")
    for alpha in alpha_values[1:]:  # skip 0
        phi = phi_all[alpha]
        ax.plot(tau_grid, phi, label=f"φ_α, α={alpha}")
    ax.set_xlim(0, 10)
    ax.set_xlabel("τ")
    ax.set_ylabel("kernel value")
    ax.set_title("Equilibrium Kernels φ_α (Transient Impact)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    alpha_plot = alpha_values[1:]
    resids = [results["transient"][a]["residual_direct"] for a in alpha_plot]
    agg_errs = [results["transient"][a]["aggregation_error"] for a in alpha_plot]
    diffs = [results["transient"][a]["direct_vs_branch"] for a in alpha_plot]
    x = np.arange(len(alpha_plot))
    width = 0.25
    ax.bar(x - width, resids, width, label="Eq. residual (direct)")
    ax.bar(x, agg_errs, width, label="Aggregation error")
    ax.bar(x + width, diffs, width, label="Direct vs Branch diff")
    ax.set_xticks(x)
    ax.set_xticklabels([f"α={a}" for a in alpha_plot])
    ax.set_yscale("log")
    ax.set_title("Residuals and Errors by α")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "exp1_kernels.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # Residual plot across alpha
    fig, ax = plt.subplots(figsize=(8, 5))
    tau_plot = tau_grid[:400]
    for alpha in alpha_values[1:]:
        phi_dir = phi_all[alpha]
        res_arr = compute_equilibrium_residual(
            phi_dir, K_vals, tau_grid, horizon, Gp_vals, G0, alpha, lam_grid=lam_grid
        )
        ax.plot(tau_plot, res_arr[:400], label=f"α={alpha}")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("τ")
    ax.set_ylabel("residual")
    ax.set_title("Equilibrium Residual (Id - α D_ν I) φ - D_ν K")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "exp1_residuals.png"), dpi=150, bbox_inches="tight")
    plt.close()

    print(f"\nPlots saved to {RESULTS_DIR}/exp1_*.png")
    return results


if __name__ == "__main__":
    run_exp_1()
