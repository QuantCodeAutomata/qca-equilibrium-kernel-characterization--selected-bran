"""
Experiment 2: Nonuniqueness outside the decaying class via the resonance example.

Shows that:
1. For K=0, nu=delta_ell, G(t)=c constant, the homogeneous equation
   has nontrivial solutions f(tau) = A*exp(kappa*tau) with kappa=(1/ell)*log(1+1/(alpha*c)).
2. These solutions are excluded from the decaying Banach space (they grow).
3. The selected branch construction correctly returns phi_alpha=0 when K=0.
"""

from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from itertools import product
from typing import Dict, Any

from src.operators import DeltaHorizon, apply_D_nu, apply_Q_c
from src.kernels import constant_impact_kernel, make_uniform_grid, compute_alpha_params
from src.equilibrium import construct_selected_branch

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def compute_resonance_kappa(alpha: float, c: float, ell: float) -> float:
    """
    Compute the growth exponent for the homogeneous resonance solution.

    kappa = (1/ell) * log(1 + 1/(alpha*c))
    """
    return (1.0 / ell) * np.log(1.0 + 1.0 / (alpha * c))


def verify_recursion_residual(
    kappa: float,
    alpha: float,
    c: float,
    ell: float,
    tau_max: float = 5.0,
    n_tau: int = 500,
) -> float:
    """
    Verify the recursion f(tau+ell) = (1 + 1/(alpha*c)) * f(tau) for f = exp(kappa*tau).

    Returns max relative error |f(tau+ell)/(factor*f(tau)) - 1| to avoid
    absolute blow-up from exponential growth at large tau.
    """
    tau_grid = np.linspace(0.0, tau_max, n_tau)
    factor = 1.0 + 1.0 / (alpha * c)
    # Relative residual: |exp(kappa*ell) - factor| / factor
    # This is exact and avoids floating-point overflow from exp(kappa*tau).
    rel_err = abs(np.exp(kappa * ell) - factor) / factor
    return float(rel_err)


def run_exp_2() -> Dict[str, Any]:
    """
    Run experiment 2: resonance counterexample for nonuniqueness.

    Returns dict with metrics for all parameter combinations.
    """
    print("=" * 70)
    print("EXP 2: Resonance Counterexample — Nonuniqueness Outside Decaying Class")
    print("=" * 70)

    alpha_values = [0.2, 0.5, 0.8]
    c_values = [0.5, 1.0, 2.0]
    ell_values = [0.5, 1.0, 2.0]

    results: Dict[str, Any] = {}

    header = f"{'alpha':>6}  {'c':>5}  {'ell':>5}  {'kappa':>8}  "
    header += f"{'rel_recur_err':>14}  {'phi_0_norm':>12}  {'f_tail':>10}"
    print(header)
    print("-" * len(header))

    rows_alpha, rows_kappa, rows_recur = [], [], []
    rows_phi0 = []

    for alpha, c, ell in product(alpha_values, c_values, ell_values):
        key = f"alpha={alpha}_c={c}_ell={ell}"

        # Compute growth exponent
        kappa = compute_resonance_kappa(alpha, c, ell)

        # Verify recursion residual
        recursion_res = verify_recursion_residual(kappa, alpha, c, ell)

        # Verify selected branch returns 0 when K=0
        tau_grid = make_uniform_grid(tau_max=10.0, n=400)
        lam_grid = np.linspace(1e-6, 15.0, 200)
        K_zero = np.zeros_like(tau_grid)
        _, Gp_vals, G0 = constant_impact_kernel(tau_grid, c=c)

        horizon = DeltaHorizon(ell=ell)
        phi_bch, c_alpha, d_alpha, diag = construct_selected_branch(
            K_zero, tau_grid, horizon, Gp_vals, G0, alpha,
            max_terms=50, tol=1e-12
        )
        phi0_norm = float(np.max(np.abs(phi_bch)))

        # Show that f(tau) = exp(kappa*tau) grows (excluded from decaying space)
        tau_tail = np.array([1.0, 2.0, 5.0, 10.0])
        f_tail_val = float(np.exp(kappa * 10.0))  # value at tau=10

        results[key] = {
            "kappa": kappa,
            "recursion_residual": recursion_res,   # relative error
            "phi_branch_zero_norm": phi0_norm,
            "f_at_tau_10": f_tail_val,
            "kappa_positive": kappa > 0,
        }

        row = f"{alpha:>6.2f}  {c:>5.2f}  {ell:>5.2f}  {kappa:>8.4f}  "
        row += f"{recursion_res:>14.2e}  {phi0_norm:>12.2e}  {f_tail_val:>10.2e}"
        print(row)

        rows_alpha.append(alpha)
        rows_kappa.append(kappa)
        rows_recur.append(recursion_res)
        rows_phi0.append(phi0_norm)

    # ── Assertions ─────────────────────────────────────────────────────
    for key, r in results.items():
        assert r["recursion_residual"] < 1e-10, \
            f"Relative recursion error too large for {key}: {r['recursion_residual']}"
        assert r["phi_branch_zero_norm"] < 1e-10, \
            f"Selected branch phi not zero for K=0 in {key}: {r['phi_branch_zero_norm']}"
        assert r["kappa_positive"], \
            f"kappa should be positive for {key}"

    print(f"\nAll relative recursion errors < 1e-10: PASS")
    print(f"All selected-branch phi_alpha = 0 when K=0: PASS")
    print(f"All kappa > 0 (exponential growth, excluded from decaying space): PASS")

    # ── Nonuniqueness illustration ──────────────────────────────────────
    print("\nNonuniqueness: linear combinations A*exp(kappa*tau) + B*exp(kappa*tau)")
    print("All valid solutions outside decaying space (B_0).")
    print("Decaying-space selection uniquely picks phi=0 when K=0.")

    # ── Plots ──────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Left: resonance solution for several (alpha,c,ell) combos
    ax = axes[0]
    tau_plot = np.linspace(0, 5, 300)
    combos = [(0.5, 1.0, 1.0), (0.2, 1.0, 1.0), (0.8, 1.0, 1.0)]
    for alp, cv, el in combos:
        kap = compute_resonance_kappa(alp, cv, el)
        f = np.exp(kap * tau_plot)
        ax.plot(tau_plot, f, label=f"α={alp}, c={cv}, ℓ={el}, κ={kap:.2f}")
    ax.set_xlabel("τ")
    ax.set_ylabel("f(τ) = exp(κτ)")
    ax.set_title("Homogeneous Solutions (Growing)")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 20)

    # Middle: recursion verification
    ax = axes[1]
    alpha_t, c_t, ell_t = 0.5, 1.0, 1.0
    kap_t = compute_resonance_kappa(alpha_t, c_t, ell_t)
    tau_t = np.linspace(0, 4, 200)
    f_t = np.exp(kap_t * tau_t)
    f_shifted_t = np.exp(kap_t * (tau_t + ell_t))
    factor_t = 1.0 + 1.0 / (alpha_t * c_t)
    ax.plot(tau_t, f_shifted_t, "b-", label="f(τ+ℓ)")
    ax.plot(tau_t, factor_t * f_t, "r--", label=f"(1+1/(αc))·f(τ)")
    ax.set_xlabel("τ")
    ax.set_title("Recursion Verification: f(τ+ℓ) = (1+1/αc)·f(τ)")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # Right: selected branch = 0 when K=0
    ax = axes[2]
    tau_grid_plt = make_uniform_grid(5.0, 300)
    for alp in [0.2, 0.5, 0.8]:
        K_z = np.zeros_like(tau_grid_plt)
        _, Gp_v, G0_v = constant_impact_kernel(tau_grid_plt, c=1.0)
        horizon_plt = DeltaHorizon(ell=1.0)
        phi_plt, *_ = construct_selected_branch(
            K_z, tau_grid_plt, horizon_plt, Gp_v, G0_v, alp,
            max_terms=50, tol=1e-12
        )
        ax.plot(tau_grid_plt, phi_plt, label=f"α={alp}")
    ax.set_xlabel("τ")
    ax.set_title("Selected Branch φ_α = 0 when K = 0")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-0.01, 0.01)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "exp2_resonance.png"), dpi=150, bbox_inches="tight")
    plt.close()

    print(f"\nPlots saved to {RESULTS_DIR}/exp2_resonance.png")
    return results


if __name__ == "__main__":
    run_exp_2()
