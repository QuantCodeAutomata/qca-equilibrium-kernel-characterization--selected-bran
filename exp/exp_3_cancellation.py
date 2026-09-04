"""
Experiment 3: Direct-signal decomposition and exact cancellation of the
untransformed signal term.

Validates:
1. K_alpha = A(alpha,G0)*K + R_alpha decomposition
2. A(alpha,G0) = [1-(1-alpha)*G0]/[1+alpha*G0] vanishes when G0*(1-alpha)=1
3. Near-zero asymptotic exponent of K_alpha vs K under cancellation / no cancellation
4. Robustness across smooth and rough kernel families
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
    GammaHorizon,
    apply_H, apply_D_nu, apply_I, apply_S_nu_vectorized,
    weighted_sup_norm,
)
from src.kernels import (
    ou_signal_kernel, rough_signal_kernel,
    ou_impact_kernel, cancellation_impact_kernel,
    make_uniform_grid, make_log_uniform_grid, make_lambda_grid,
    cancellation_coefficient,
)
from src.equilibrium import (
    solve_equilibrium_direct, construct_selected_branch,
    compute_K_alpha,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def compute_remainder(
    phi_vals: np.ndarray,
    K_vals: np.ndarray,
    tau_grid: np.ndarray,
    horizon: GammaHorizon,
    Gp_vals: np.ndarray,
    G0: float,
    alpha: float,
    lam_grid: np.ndarray,
) -> np.ndarray:
    """
    Compute R_alpha from the paper's decomposition formula.

    R_alpha = H*phi + G0/(1+alpha*G0) * [S_nu*K + alpha*G0*S_nu*phi + alpha*(S_nu-Id)*H*phi]
    """
    denom = 1.0 + alpha * G0
    H_phi = apply_H(phi_vals, tau_grid, Gp_vals)
    S_K = apply_S_nu_vectorized(K_vals, tau_grid, horizon, lam_grid=lam_grid)
    S_phi = apply_S_nu_vectorized(phi_vals, tau_grid, horizon, lam_grid=lam_grid)
    S_Hphi = apply_S_nu_vectorized(H_phi, tau_grid, horizon, lam_grid=lam_grid)
    D_Hphi = S_Hphi - H_phi  # (S_nu - Id) H phi

    R = H_phi + (G0 / denom) * (S_K + alpha * G0 * S_phi + alpha * D_Hphi)
    return R


def estimate_local_exponent(
    tau_grid: np.ndarray,
    f_vals: np.ndarray,
    tau_lo: float = 1e-4,
    tau_hi: float = 0.1,
    n_windows: int = 5,
) -> float:
    """
    Estimate local power-law exponent of |f| near tau=0 by log-log regression.

    Uses multiple shrinking windows tau in [eps, c*eps] for robustness.
    Returns mean slope across windows.
    """
    slopes = []
    eps_vals = np.geomspace(tau_lo, tau_hi / 4, n_windows)

    for eps in eps_vals:
        mask = (tau_grid >= eps) & (tau_grid <= 4 * eps)
        if np.sum(mask) < 3:
            continue
        t_w = tau_grid[mask]
        f_w = np.abs(f_vals[mask])
        # Exclude zeros
        pos = f_w > 1e-20
        if np.sum(pos) < 3:
            continue
        log_t = np.log(t_w[pos])
        log_f = np.log(f_w[pos])
        if log_t.ptp() < 1e-10:
            continue
        slope = np.polyfit(log_t, log_f, 1)[0]
        slopes.append(slope)

    return float(np.mean(slopes)) if slopes else float("nan")


def run_exp_3() -> Dict[str, Any]:
    """
    Run experiment 3: direct-signal decomposition and cancellation.

    Returns dict with metrics.
    """
    print("=" * 70)
    print("EXP 3: Direct-Signal Decomposition and Cancellation")
    print("=" * 70)

    xi, beta = 1.0, 1.0
    horizon = GammaHorizon(xi=xi, beta=beta)
    lam_grid = make_lambda_grid(lam_max=20.0, n=300)
    Theta = 0.3
    kappa = 1.0

    alpha_values = [0.25, 0.5, 0.75]
    H_values = [0.1, 0.2, 0.35]  # roughness
    mu_rough = 1.0  # rough kernel decay

    results: Dict[str, Any] = {}

    # ══════════════════════════════════════════════════════════════════════
    # A) Smooth kernel K = exp(-t)
    # ══════════════════════════════════════════════════════════════════════
    print("\n--- A) Smooth Signal Kernel K = exp(-τ) ---")
    tau_grid = make_uniform_grid(tau_max=20.0, n=800)
    gamma = 1.0
    K_smooth = ou_signal_kernel(tau_grid, gamma=gamma)

    header = f"{'alpha':>6}  {'G0':>6}  {'A(α,G0)':>10}  {'cancel':>8}  "
    header += f"{'decomp_res':>12}  {'slope_K':>9}  {'slope_Kalpha':>12}"
    print(header)
    print("-" * len(header))

    for alpha in alpha_values:
        for cancel in [False, True]:
            if cancel:
                G_vals, Gp_vals, G0 = cancellation_impact_kernel(tau_grid, alpha, Theta, kappa)
            else:
                G_vals, Gp_vals, G0 = ou_impact_kernel(tau_grid, Theta=Theta, kappa=kappa)

            A = cancellation_coefficient(alpha, G0)

            # Solve equilibrium
            phi_vals, _ = solve_equilibrium_direct(
                K_smooth, tau_grid, horizon, Gp_vals, G0, alpha, lam_grid=lam_grid
            )

            # Price kernel
            K_alpha_vals = compute_K_alpha(K_smooth, phi_vals, tau_grid, Gp_vals, G0)

            # Remainder
            R_alpha = compute_remainder(phi_vals, K_smooth, tau_grid, horizon,
                                        Gp_vals, G0, alpha, lam_grid)

            # Decomposition residual
            decomp_res = weighted_sup_norm(K_alpha_vals - A * K_smooth - R_alpha, tau_grid)

            # Near-zero slopes
            slope_K = estimate_local_exponent(tau_grid, K_smooth)
            slope_Ka = estimate_local_exponent(tau_grid, K_alpha_vals)

            key = f"smooth_alpha={alpha}_cancel={cancel}"
            results[key] = {
                "alpha": alpha, "G0": G0, "A": A,
                "cancel": cancel,
                "decomp_residual": decomp_res,
                "slope_K": slope_K,
                "slope_Kalpha": slope_Ka,
            }

            row = f"{alpha:>6.2f}  {G0:>6.3f}  {A:>10.4f}  {'YES' if cancel else 'NO':>8}  "
            row += f"{decomp_res:>12.2e}  {slope_K:>9.3f}  {slope_Ka:>12.3f}"
            print(row)

            # Verify cancellation
            if cancel:
                assert abs(A) < 1e-10, f"A should be 0 under cancellation, got {A}"
            else:
                assert abs(A) > 0.01, f"A should be nonzero without cancellation, got {A}"

    # ══════════════════════════════════════════════════════════════════════
    # B) Rough signal kernels
    # ══════════════════════════════════════════════════════════════════════
    print("\n--- B) Rough Signal Kernels K(τ) = τ^(H-0.5) * exp(-τ) ---")

    # Use log-uniform grid for near-zero resolution
    tau_grid_rough = make_log_uniform_grid(
        tau_min=1e-5, tau_switch=1.0, tau_max=10.0, n_log=300, n_lin=400
    )

    for H in H_values:
        a = H - 0.5  # exponent
        K_rough = rough_signal_kernel(tau_grid_rough, H=H, mu=mu_rough)
        lam_grid_rough = make_lambda_grid(lam_max=15.0, n=200)

        for alpha in [0.5]:  # single alpha for rough test
            for cancel in [False, True]:
                if cancel:
                    G_vals_r, Gp_vals_r, G0_r = cancellation_impact_kernel(
                        tau_grid_rough, alpha, Theta, kappa
                    )
                else:
                    G_vals_r, Gp_vals_r, G0_r = ou_impact_kernel(
                        tau_grid_rough, Theta=Theta, kappa=kappa
                    )

                A_r = cancellation_coefficient(alpha, G0_r)

                phi_r, _ = solve_equilibrium_direct(
                    K_rough, tau_grid_rough, horizon, Gp_vals_r, G0_r, alpha,
                    lam_grid=lam_grid_rough
                )
                K_alpha_r = compute_K_alpha(K_rough, phi_r, tau_grid_rough, Gp_vals_r, G0_r)

                R_alpha_r = compute_remainder(
                    phi_r, K_rough, tau_grid_rough, horizon,
                    Gp_vals_r, G0_r, alpha, lam_grid_rough
                )
                decomp_res_r = weighted_sup_norm(K_alpha_r - A_r * K_rough - R_alpha_r,
                                                  tau_grid_rough)

                slope_K_r = estimate_local_exponent(tau_grid_rough, K_rough)
                slope_Ka_r = estimate_local_exponent(tau_grid_rough, K_alpha_r)

                key = f"rough_H={H}_alpha={alpha}_cancel={cancel}"
                results[key] = {
                    "H": H, "a": a, "alpha": alpha, "G0": G0_r, "A": A_r,
                    "cancel": cancel,
                    "decomp_residual": decomp_res_r,
                    "slope_K": slope_K_r,
                    "slope_Kalpha": slope_Ka_r,
                    "theoretical_slope_no_cancel": a,
                }

                row = (f"H={H:.2f} (a={a:.2f})  alpha={alpha:.2f}  "
                       f"cancel={'YES':4}  A={A_r:.4f}  "
                       f"decomp={decomp_res_r:.2e}  "
                       f"slope_K={slope_K_r:.3f}  slope_Ka={slope_Ka_r:.3f}  "
                       f"(theory={a:.3f})")
                print(row)

    # ══════════════════════════════════════════════════════════════════════
    # Plots
    # ══════════════════════════════════════════════════════════════════════
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: Smooth kernel decomposition
    ax = axes[0]
    tau_plt = make_uniform_grid(20.0, 800)
    K_plt = ou_signal_kernel(tau_plt, gamma=1.0)
    alpha_plt = 0.5

    for cancel, ls in [(False, "-"), (True, "--")]:
        if cancel:
            _, Gp_p, G0_p = cancellation_impact_kernel(tau_plt, alpha_plt, Theta, kappa)
        else:
            _, Gp_p, G0_p = ou_impact_kernel(tau_plt, Theta=Theta, kappa=kappa)

        phi_p, _ = solve_equilibrium_direct(K_plt, tau_plt, horizon, Gp_p, G0_p,
                                             alpha_plt, lam_grid=lam_grid)
        Ka_p = compute_K_alpha(K_plt, phi_p, tau_plt, Gp_p, G0_p)
        A_p = cancellation_coefficient(alpha_plt, G0_p)
        label = f"K_α cancel={cancel}, A={A_p:.3f}"
        ax.plot(tau_plt[:200], Ka_p[:200], ls=ls, label=label)

    ax.plot(tau_plt[:200], K_plt[:200], "k:", lw=1.5, label="K (signal)")
    ax.set_xlabel("τ")
    ax.set_ylabel("kernel value")
    ax.set_title(f"Signal-Driven Price Kernel K_α (α={alpha_plt})")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Right: Log-log comparison for rough kernel
    ax = axes[1]
    H_plt = 0.2
    a_plt = H_plt - 0.5
    tau_plt_r = make_log_uniform_grid(1e-5, 1.0, 10.0, 300, 400)
    K_plt_r = rough_signal_kernel(tau_plt_r, H=H_plt, mu=1.0)
    lam_plt_r = make_lambda_grid(15.0, 200)

    for cancel, ls in [(False, "-"), (True, "--")]:
        if cancel:
            _, Gp_rp, G0_rp = cancellation_impact_kernel(tau_plt_r, 0.5, Theta, kappa)
        else:
            _, Gp_rp, G0_rp = ou_impact_kernel(tau_plt_r, Theta=Theta, kappa=kappa)
        phi_rp, _ = solve_equilibrium_direct(K_plt_r, tau_plt_r, horizon, Gp_rp, G0_rp,
                                              0.5, lam_grid=lam_plt_r)
        Ka_rp = compute_K_alpha(K_plt_r, phi_rp, tau_plt_r, Gp_rp, G0_rp)
        A_rp = cancellation_coefficient(0.5, G0_rp)
        label = f"K_α cancel={cancel}"
        mask_log = (tau_plt_r > 1e-5) & (tau_plt_r < 1.0)
        ax.loglog(tau_plt_r[mask_log], np.abs(Ka_rp[mask_log]), ls=ls, label=label)

    mask_log = (tau_plt_r > 1e-5) & (tau_plt_r < 1.0)
    ax.loglog(tau_plt_r[mask_log], K_plt_r[mask_log], "k:", lw=1.5, label="K signal")
    # Reference slope
    t_ref = tau_plt_r[mask_log]
    ax.loglog(t_ref, t_ref ** a_plt * 0.5, "gray", lw=0.8, ls=":", label=f"τ^{a_plt:.2f}")

    ax.set_xlabel("τ (log scale)")
    ax.set_ylabel("|kernel| (log scale)")
    ax.set_title(f"Rough Kernel Near-Zero (H={H_plt}, a={a_plt:.2f})")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "exp3_decomposition.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # Log-log slopes summary plot
    rough_results = {k: v for k, v in results.items() if k.startswith("rough")}
    fig2, ax2 = plt.subplots(figsize=(8, 5))
    for cancel in [False, True]:
        Hs = [v["H"] for k, v in rough_results.items() if v["cancel"] == cancel]
        slopes = [v["slope_Kalpha"] for k, v in rough_results.items() if v["cancel"] == cancel]
        theory = [v["theoretical_slope_no_cancel"] for k, v in rough_results.items()
                  if v["cancel"] == cancel]
        label = f"K_α slope ({'cancel' if cancel else 'no cancel'})"
        ax2.plot(Hs, slopes, "o-" if not cancel else "s--", label=label)
    theory_h = [H - 0.5 for H in H_values]
    ax2.plot(H_values, theory_h, "k:", lw=1.5, label="Theoretical a = H-0.5")
    ax2.set_xlabel("H (roughness exponent)")
    ax2.set_ylabel("Estimated local slope near τ=0")
    ax2.set_title("Near-Zero Asymptotic Exponents of K_α")
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "exp3_loglog.png"), dpi=150, bbox_inches="tight")
    plt.close()

    print(f"\nPlots saved to {RESULTS_DIR}/exp3_*.png")
    return results


if __name__ == "__main__":
    run_exp_3()
