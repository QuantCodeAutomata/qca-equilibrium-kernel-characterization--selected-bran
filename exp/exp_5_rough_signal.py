"""
Experiment 5: Rough-signal regularity under Gamma-distributed horizons.

Validates:
1. Without cancellation: K_alpha retains roughness exponent H (slope a=H-0.5)
2. Under cancellation: direct rough term disappears; local exponent improves by xi
3. Critical threshold xi > 1/2 - H for Brownian-compatible regularity
4. Beta robustness: varying beta changes scale but not threshold conclusion
"""

from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from typing import Dict, Any, List

from src.operators import (
    GammaHorizon, apply_S_nu_vectorized, weighted_sup_norm,
)
from src.kernels import (
    rough_signal_kernel, ou_impact_kernel, cancellation_impact_kernel,
    make_log_uniform_grid, make_lambda_grid,
)
from src.equilibrium import (
    solve_equilibrium_direct, compute_K_alpha,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def check_resonance(a: float, xi: float, n_max: int = 10) -> bool:
    """
    Check if (a + m*xi) is an integer for any m=1,...,n_max.

    Returns True if resonant (should be excluded), False otherwise.
    """
    for m in range(1, n_max + 1):
        val = a + m * xi
        if abs(val - round(val)) < 1e-8:
            return True
    return False


def estimate_exponent(
    tau_grid: np.ndarray,
    f_vals: np.ndarray,
    tau_lo: float = 1e-4,
    tau_hi: float = 0.05,
    n_windows: int = 6,
) -> float:
    """
    Estimate local power-law exponent near tau=0 via log-log regression.
    Uses multiple shrinking windows for stability.
    """
    slopes = []
    eps_list = np.geomspace(tau_lo, tau_hi / 3.0, n_windows)

    for eps in eps_list:
        mask = (tau_grid >= eps) & (tau_grid <= 4.0 * eps)
        if np.sum(mask) < 3:
            continue
        t_w = tau_grid[mask]
        f_w = np.abs(f_vals[mask])
        pos = f_w > 1e-20
        if np.sum(pos) < 3:
            continue
        lt = np.log(t_w[pos])
        lf = np.log(f_w[pos])
        if lt.ptp() < 1e-10:
            continue
        slope = np.polyfit(lt, lf, 1)[0]
        slopes.append(slope)

    return float(np.mean(slopes)) if slopes else float("nan")


def classify_regime(H: float, xi: float) -> str:
    """Classify the cancellation regime given H and xi."""
    a = H - 0.5
    b = a + xi
    if xi >= 1.0:
        return "xi>=1: O(tau^{a+1}) smoother"
    elif b < 0.0:
        return f"b=a+xi={b:.3f}<0: tau^b regime"
    else:
        return f"b=a+xi={b:.3f}>0: ell_alpha + C*tau^b"


def theoretical_exponent(H: float, xi: float, cancel: bool) -> float:
    """
    Return the theoretical local exponent of K_alpha near tau=0.

    Without cancellation: a = H - 0.5
    With cancellation:
      - If xi >= 1: smooth (exponent approximately 0 or 1)
      - If b = a+xi < 0: exponent = b = a+xi
      - If b >= 0: 0 (constant leading term ell_alpha)
    """
    if not cancel:
        return H - 0.5
    a = H - 0.5
    b = a + xi
    if xi >= 1.0:
        return 0.0  # smooth
    if b < 0.0:
        return b
    return 0.0  # ell_alpha dominates


def run_exp_5() -> Dict[str, Any]:
    """
    Run experiment 5: rough-signal regularity under Gamma horizons.

    Returns dict with regularity metrics.
    """
    print("=" * 70)
    print("EXP 5: Rough-Signal Regularity Under Gamma Horizons")
    print("=" * 70)

    # ── Grid ─────────────────────────────────────────────────────────────
    tau_min = 1e-5
    tau_switch = 0.5
    tau_max = 10.0
    n_log = 250
    n_lin = 350
    tau_grid = make_log_uniform_grid(tau_min, tau_switch, tau_max, n_log, n_lin)

    mu_rough = 1.0  # rough kernel decay
    alpha = 0.5
    Theta = 0.3
    kappa_impact = 1.0

    # Sweep parameters
    H_values = [0.1, 0.2, 0.35, 0.45]
    xi_values = [0.1, 0.3, 0.5, 0.8, 1.2]
    beta_values = [0.5, 1.0, 2.0, 5.0]  # robustness
    beta_main = 1.0

    results: Dict[str, Any] = {}

    # ══════════════════════════════════════════════════════════════════════
    # Main sweep: H x xi, beta=1
    # ══════════════════════════════════════════════════════════════════════
    print("\n--- Main Sweep: H × ξ, β=1, α=0.5 ---")
    header = (f"{'H':>5}  {'a':>6}  {'xi':>5}  {'resonant':>9}  "
              f"{'cancel':>8}  {'theory_exp':>11}  {'est_exp':>10}  {'threshold':>10}")
    print(header)
    print("-" * len(header))

    for H in H_values:
        a = H - 0.5
        K_vals = rough_signal_kernel(tau_grid, H=H, mu=mu_rough)
        lam_grid = make_lambda_grid(lam_max=15.0, n=200)

        for xi in xi_values:
            # Check resonance
            resonant = check_resonance(a, xi, n_max=10)

            horizon = GammaHorizon(xi=xi, beta=beta_main)

            for cancel in [False, True]:
                try:
                    if cancel:
                        _, Gp_vals, G0 = cancellation_impact_kernel(
                            tau_grid, alpha, Theta, kappa_impact
                        )
                    else:
                        _, Gp_vals, G0 = ou_impact_kernel(
                            tau_grid, Theta=Theta, kappa=kappa_impact
                        )

                    phi_vals, eq_resid = solve_equilibrium_direct(
                        K_vals, tau_grid, horizon, Gp_vals, G0, alpha, lam_grid=lam_grid
                    )
                    K_alpha_vals = compute_K_alpha(K_vals, phi_vals, tau_grid, Gp_vals, G0)

                    # Estimate local exponent of K_alpha near zero
                    est_exp = estimate_exponent(tau_grid, K_alpha_vals,
                                                tau_lo=1e-5, tau_hi=0.02)
                    theory_exp = theoretical_exponent(H, xi, cancel)

                    # Above-threshold classification (for cancellation)
                    threshold_met = (xi > 0.5 - H) if cancel else None

                    key = f"H={H}_xi={xi}_cancel={cancel}"
                    results[key] = {
                        "H": H, "a": a, "xi": xi, "cancel": cancel,
                        "resonant": resonant,
                        "theoretical_exponent": theory_exp,
                        "estimated_exponent": est_exp,
                        "threshold_met": threshold_met,
                        "equilibrium_residual": float(eq_resid),
                        "regime": classify_regime(H, xi),
                    }

                    thr_str = "YES" if (threshold_met is True) else (
                        "NO" if (threshold_met is False) else "N/A")
                    row = (f"{H:>5.2f}  {a:>6.3f}  {xi:>5.2f}  "
                           f"{'YES' if resonant else 'NO':>9}  "
                           f"{'YES' if cancel else 'NO':>8}  "
                           f"{theory_exp:>11.3f}  {est_exp:>10.3f}  {thr_str:>10}")
                    print(row)

                except Exception as e:
                    print(f"  SKIP H={H} xi={xi} cancel={cancel}: {e}")

    # ══════════════════════════════════════════════════════════════════════
    # Beta robustness sweep
    # ══════════════════════════════════════════════════════════════════════
    print("\n--- Beta Robustness (H=0.2, xi=0.3, cancel=True) ---")
    H_rob = 0.2
    xi_rob = 0.3
    a_rob = H_rob - 0.5
    K_rob = rough_signal_kernel(tau_grid, H=H_rob, mu=mu_rough)
    lam_grid_rob = make_lambda_grid(lam_max=15.0, n=200)

    for beta_r in beta_values:
        horizon_r = GammaHorizon(xi=xi_rob, beta=beta_r)
        _, Gp_r, G0_r = cancellation_impact_kernel(tau_grid, alpha, Theta, kappa_impact)
        phi_r, _ = solve_equilibrium_direct(
            K_rob, tau_grid, horizon_r, Gp_r, G0_r, alpha, lam_grid=lam_grid_rob
        )
        Ka_r = compute_K_alpha(K_rob, phi_r, tau_grid, Gp_r, G0_r)
        est_r = estimate_exponent(tau_grid, Ka_r, tau_lo=1e-5, tau_hi=0.02)
        theory_r = theoretical_exponent(H_rob, xi_rob, cancel=True)
        print(f"  beta={beta_r:.1f}: est_exp={est_r:.3f}, theory={theory_r:.3f}")
        results[f"beta_rob_beta={beta_r}"] = {
            "beta": beta_r, "estimated_exponent": est_r, "theoretical_exponent": theory_r,
            "threshold_met": xi_rob > 0.5 - H_rob,
        }

    # ══════════════════════════════════════════════════════════════════════
    # Plots
    # ══════════════════════════════════════════════════════════════════════
    # Plot 1: Estimated vs theoretical exponents
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    colors_map = plt.cm.viridis(np.linspace(0, 1, len(H_values)))
    for i, H in enumerate(H_values):
        a = H - 0.5
        xis_no_cancel = []
        ests_no_cancel = []
        xis_cancel = []
        ests_cancel = []
        for xi in xi_values:
            key_nc = f"H={H}_xi={xi}_cancel=False"
            key_c = f"H={H}_xi={xi}_cancel=True"
            if key_nc in results:
                xis_no_cancel.append(xi)
                ests_no_cancel.append(results[key_nc]["estimated_exponent"])
            if key_c in results:
                xis_cancel.append(xi)
                ests_cancel.append(results[key_c]["estimated_exponent"])

        if xis_no_cancel:
            ax.plot(xis_no_cancel, ests_no_cancel, "o-",
                    color=colors_map[i], label=f"H={H} no cancel")
        if xis_cancel:
            ax.plot(xis_cancel, ests_cancel, "s--",
                    color=colors_map[i], label=f"H={H} cancel")
        # Theoretical threshold
        threshold = 0.5 - H
        ax.axvline(threshold, color=colors_map[i], lw=0.7, ls=":", alpha=0.6)

    ax.axhline(0.0, color="k", lw=0.8, ls="--", label="Brownian threshold (exp=0)")
    ax.set_xlabel("ξ (Gamma shape)")
    ax.set_ylabel("Estimated local exponent of K_α")
    ax.set_title("Near-Zero Exponents vs ξ\n(dashed: cancel, solid: no cancel)")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, alpha=0.3)

    # Plot 2: Kernel K_alpha near zero for specific combos
    ax = axes[1]
    mask_near = (tau_grid > 1e-5) & (tau_grid < 0.5)
    for H in [0.1, 0.35]:
        a = H - 0.5
        K_v = rough_signal_kernel(tau_grid, H=H, mu=mu_rough)
        for xi, cancel, ls in [(0.3, False, "-"), (0.3, True, "--"), (1.2, True, ":")]:
            try:
                horizon_p = GammaHorizon(xi=xi, beta=1.0)
                if cancel:
                    _, Gp_p, G0_p = cancellation_impact_kernel(
                        tau_grid, alpha, Theta, kappa_impact
                    )
                else:
                    _, Gp_p, G0_p = ou_impact_kernel(tau_grid, Theta=Theta, kappa=kappa_impact)
                phi_p, _ = solve_equilibrium_direct(
                    K_v, tau_grid, horizon_p, Gp_p, G0_p, alpha,
                    lam_grid=make_lambda_grid(15.0, 200)
                )
                Ka_p = compute_K_alpha(K_v, phi_p, tau_grid, Gp_p, G0_p)
                label = f"H={H}, ξ={xi}, {'C' if cancel else 'NC'}"
                ax.loglog(tau_grid[mask_near], np.abs(Ka_p[mask_near]), ls=ls, label=label)
            except Exception:
                pass

    ax.set_xlabel("τ (log)")
    ax.set_ylabel("|K_α(τ)| (log)")
    ax.set_title("Price Kernel Near Zero (Rough Signal)")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "exp5_exponents.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # Kernel plot for a few representative combos
    fig2, axes2 = plt.subplots(2, 2, figsize=(14, 10))
    combos_plot = [
        (0.2, 0.3, False, "H=0.2, ξ=0.3, no cancel"),
        (0.2, 0.3, True, "H=0.2, ξ=0.3, cancel"),
        (0.2, 1.2, True, "H=0.2, ξ=1.2, cancel"),
        (0.35, 0.3, True, "H=0.35, ξ=0.3, cancel"),
    ]
    for ax2, (H, xi, cancel, title) in zip(axes2.ravel(), combos_plot):
        K_v = rough_signal_kernel(tau_grid, H=H, mu=mu_rough)
        horizon_p = GammaHorizon(xi=xi, beta=1.0)
        if cancel:
            _, Gp_p, G0_p = cancellation_impact_kernel(
                tau_grid, alpha, Theta, kappa_impact
            )
        else:
            _, Gp_p, G0_p = ou_impact_kernel(tau_grid, Theta=Theta, kappa=kappa_impact)
        try:
            phi_p, _ = solve_equilibrium_direct(
                K_v, tau_grid, horizon_p, Gp_p, G0_p, alpha,
                lam_grid=make_lambda_grid(15.0, 200)
            )
            Ka_p = compute_K_alpha(K_v, phi_p, tau_grid, Gp_p, G0_p)
            mask = (tau_grid > 1e-5) & (tau_grid < 5.0)
            ax2.loglog(tau_grid[mask], np.abs(K_v[mask]), "k--", label="K", lw=1.5)
            ax2.loglog(tau_grid[mask], np.abs(Ka_p[mask]), "b-", label="K_α")
            # Reference slopes
            t_ref = tau_grid[mask]
            a_v = H - 0.5
            ax2.loglog(t_ref, (t_ref ** a_v) * 0.3, "gray", ls=":", lw=0.8,
                       label=f"τ^{a_v:.2f}")
        except Exception:
            pass
        ax2.set_title(title, fontsize=9)
        ax2.set_xlabel("τ")
        ax2.set_ylabel("|kernel|")
        ax2.legend(fontsize=8)
        ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "exp5_kernels.png"), dpi=150, bbox_inches="tight")
    plt.close()

    print(f"\nPlots saved to {RESULTS_DIR}/exp5_*.png")
    return results


if __name__ == "__main__":
    run_exp_5()
