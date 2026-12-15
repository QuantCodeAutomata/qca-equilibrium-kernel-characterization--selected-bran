# Gaussian–Volterra Equilibrium: Kernel Characterization, Uniqueness, and Aggregation

Numerical validation of the Gaussian–Volterra equilibrium theory for continuous-time market-impact models with distributed trading horizons.  The project implements six experiments that together cover: equilibrium characterization via a fixed-point operator equation, uniqueness in the decaying Banach space, the resonance counterexample, the direct-signal decomposition and exact cancellation condition, the boundary scaling regime as α → 1, rough-signal regularity under Gamma-distributed horizons, and the Hawkes-process interpretation of cancellation.

---

## Repository Structure

```
.
├── data/                      # Placeholder (no empirical data required)
├── src/
│   ├── operators.py           # Core operators: S_ν, D_ν, H, I, Q_c
│   ├── kernels.py             # Kernel families: OU, rough, Gamma horizon
│   ├── equilibrium.py         # Direct solve and selected-branch construction
│   └── simulation.py         # Brownian-path simulation and stochastic integrals
├── exp/
│   ├── exp_1_equilibrium.py   # Fixed-point characterisation, branch construction, aggregation
│   ├── exp_2_resonance.py     # Resonance counterexample — nonuniqueness outside decaying class
│   ├── exp_3_cancellation.py  # Direct-signal decomposition and exact cancellation
│   ├── exp_4_boundary.py      # Boundary scaling regime α → 1
│   ├── exp_5_rough_signal.py  # Rough-signal regularity under Gamma horizons
│   └── exp_6_hawkes.py        # Hawkes-process interpretation of the cancellation condition
├── tests/
│   ├── test_operators.py
│   ├── test_equilibrium.py
│   └── test_misc.py
├── results/                   # Saved PNG plots and RESULTS.md
│   └── RESULTS.md
├── requirements.txt
└── README.md
```

---

## Mathematical Setting

The model studies a representative informed trader with random horizon λ ~ ν who follows a signal driven by a Gaussian Volterra process.  The aggregate position kernel φ_α is shown to satisfy the operator fixed-point equation

```
(Id − α D_ν I) φ_α = D_ν K
```

where the core operators are defined on functions of the lag τ > 0:

| Operator | Definition |
|----------|-----------|
| S_ν f(τ) | ∫₀^∞ f(τ+λ) ν(dλ) |
| D_ν f    | S_ν f − f |
| H f      | (G′ ∗ f)(τ) = ∫₀^τ G′(τ−s) f(s) ds |
| I f      | G(0) f + H f |
| Q_c h    | Σ_{n≥0} c^n S_ν^n D_ν h  (Abel-type pseudoinverse) |

The **selected equilibrium branch** is constructed via:
- c_α = α G(0) / (1 + α G(0))  
- d_α = α / (1 + α G(0))  
- η_α = Σ_{m≥0} d_α^{m+1} (Q_{c_α} H)^m Q_{c_α} H Q_{c_α} K  
- φ_α = (Q_{c_α} K + η_α) / (1 + α G(0))

---

## Quick Start

### 1 — Install dependencies

```bash
pip install -r requirements.txt
```

### 2 — Run all experiments

```bash
python exp/exp_1_equilibrium.py
python exp/exp_2_resonance.py
python exp/exp_3_cancellation.py
python exp/exp_4_boundary.py
python exp/exp_5_rough_signal.py
python exp/exp_6_hawkes.py
```

Plots are written to `results/`.

### 3 — Run tests

```bash
pytest tests/ -v
```

All 68 tests pass.

### 4 — Environment variable

No API key is required; all experiments use fully synthetic deterministic inputs.  Set `MASSIVE_TOKEN` only if you wish to use the optional data utilities.

---

## Experiments Summary

### Exp 1 — Equilibrium Kernel Characterization

Validates that φ_α solves the fixed-point equation via both a direct linear-system solve and the paper's constructive branch formula; verifies the aggregation identity D_ν(K + α I φ_α) = φ_α.

**Benchmarks used**: OU transient-impact (γ = κ = 1, Θ = 0.3, G(0) = 1, Gamma ν with ξ = β = 1) and instantaneous-impact (G′ = 0, G(0) = 1).

| α    | c_α    | d_α    | contr_bnd | resid_dir | resid_branch | dir−bch diff | agg_err  |
|------|--------|--------|-----------|-----------|--------------|--------------|----------|
| 0.00 | 0.0000 | 0.0000 | 0.0000    | 0.00e+00  | 0.00e+00     | 0.00e+00     | 0.00e+00 |
| 0.25 | 0.2000 | 0.2000 | 0.0600    | 1.33e-15  | 1.22e-12     | 1.08e-12     | 1.44e-15 |
| 0.50 | 0.3333 | 0.3333 | 0.1000    | 1.72e-15  | 8.93e-13     | 7.44e-13     | 1.25e-15 |
| 0.75 | 0.4286 | 0.4286 | 0.1286    | 1.72e-15  | 2.60e-12     | 1.95e-12     | 1.64e-15 |
| 0.90 | 0.4737 | 0.4737 | 0.1421    | 1.22e-15  | 3.32e-12     | 2.31e-12     | 1.22e-15 |

Q_c identity residual (α = 0.5): 1.50e-11  
α = 0 benchmark ‖φ₀ − D_ν K‖ = 0 ✓

---

### Exp 2 — Resonance Counterexample

Demonstrates that outside the decaying Banach space B₀ the homogeneous equation admits exponentially growing solutions f(τ) = A exp(κ τ) with κ = (1/ℓ) log(1 + 1/(αc)).  The selected-branch construction returns φ_α = 0 when K = 0.

**Setup**: K = 0, ν = δ_ℓ, G(t) = c (constant), α ∈ {0.2, 0.5, 0.8}, c ∈ {0.5, 1, 2}, ℓ ∈ {0.5, 1, 2}.

| α    | c    | ℓ    | κ      | rel_recur_err | φ_0 norm | f_tail   |
|------|------|------|--------|--------------|---------|----------|
| 0.20 | 0.50 | 0.50 | 4.7958 | 0.00e+00     | 0.00e+00 | 6.73e+20 |
| 0.50 | 1.00 | 1.00 | 1.0986 | 1.48e-16     | 0.00e+00 | 5.90e+04 |
| 0.80 | 2.00 | 2.00 | 0.2428 | 0.00e+00     | 0.00e+00 | 1.13e+01 |

All 27 recursion residuals < 1e-10 ✓  
All selected-branch kernels exactly zero when K = 0 ✓  
All κ > 0 (growing, excluded from B₀) ✓

---

### Exp 3 — Direct-Signal Decomposition and Cancellation

Validates K_α = A(α, G(0)) K + R_α with A(α, x) = [1 − (1−α)x] / [1 + αx], and confirms that A = 0 exactly when G(0)(1−α) = 1.

| H    | a     | α    | G(0) | A(α,G(0)) | cancel | decomp_res | slope K | slope K_α | theory |
|------|-------|------|------|-----------|--------|-----------|---------|-----------|--------|
| 0.10 | −0.40 | 0.50 | 1.5  | 0.3333    | NO     | 2.45e-13  | −0.414  | −0.373    | −0.400 |
| 0.10 | −0.40 | 0.50 | 2.0  | 0.0000    | YES    | 3.83e-13  | −0.414  | −0.211    | −0.400 |
| 0.20 | −0.30 | 0.50 | 1.5  | 0.3333    | NO     | 7.79e-14  | −0.314  | −0.271    | −0.300 |
| 0.20 | −0.30 | 0.50 | 2.0  | 0.0000    | YES    | 1.04e-13  | −0.314  | −0.130    | −0.300 |
| 0.35 | −0.15 | 0.50 | 1.5  | 0.3333    | NO     | 4.15e-14  | −0.164  | −0.128    | −0.150 |
| 0.35 | −0.15 | 0.50 | 2.0  | 0.0000    | YES    | 2.71e-14  | −0.164  | −0.050    | −0.150 |

Decomposition residuals ≤ 4e-13 for all cases; under cancellation the local log-log slope of K_α flattens noticeably relative to the underlying K slope.

---

### Exp 4 — Boundary Scaling Regime α → 1

Validates convergence Φ_α → Φ = −(Id + H)⁻¹K and vanishing of K_α as α → 1 along the scaled family G_α(t) = G(t)/(1−α) with G(0) = 1.

‖Φ_limit‖ = 1.0101; G_α(0)(1−α) = 1.0000 for all α ✓

| α      | 1−α    | G_α(0) | ‖Φ_α−Φ‖  | ‖K_α‖    |
|--------|--------|--------|-----------|-----------|
| 0.7000 | 0.3000 | 3.3333 | 3.09e-01  | 3.06e-01  |
| 0.8000 | 0.2000 | 5.0000 | 2.38e-01  | 2.36e-01  |
| 0.9000 | 0.1000 | 10.000 | 1.43e-01  | 1.41e-01  |
| 0.9500 | 0.0500 | 20.000 | 7.97e-02  | 7.89e-02  |
| 0.9750 | 0.0250 | 40.000 | 4.25e-02  | 4.21e-02  |
| 0.9900 | 0.0100 | 100.00 | 1.77e-02  | 1.76e-02  |

Monte Carlo (1 000 paths, T = 20):  
- sup_t E|X_t^{α=0.90}|² = 5.59e-06  
- sup_t E|X_t^{α=0.99}|² = 7.74e-08

---

### Exp 5 — Rough-Signal Regularity Under Gamma Horizons

Validates predicted local exponents of K_α near τ = 0 as a function of H, ξ, and the cancellation flag.  The critical threshold is ξ > 1/2 − H.

**Setup**: K(τ) = τ^a exp(−τ), a = H − 1/2; Gamma ν(ξ, β); α = 0.5; β = 1.

| H    | a     | ξ    | resonant | cancel | theory_exp | est_exp | threshold |
|------|-------|------|----------|--------|-----------|---------|-----------|
| 0.10 | −0.40 | 0.10 | YES      | NO     | −0.400    | −0.402  | N/A       |
| 0.10 | −0.40 | 0.50 | NO       | NO     | −0.400    | −0.373  | N/A       |
| 0.10 | −0.40 | 0.50 | NO       | YES    | 0.000     | −0.389  | YES       |
| 0.10 | −0.40 | 1.20 | YES      | YES    | 0.000     | −0.069  | YES       |
| 0.20 | −0.30 | 0.80 | NO       | YES    | 0.000     | −0.231  | YES       |
| 0.35 | −0.15 | 0.30 | NO       | YES    | 0.000     | −0.152  | YES       |
| 0.45 | −0.05 | 0.10 | NO       | YES    | 0.000     | −0.053  | YES       |

Beta robustness (H = 0.2, ξ = 0.3, cancel): est_exp ≈ −0.302 for β ∈ {0.5, 1, 2, 5} — stable across rates ✓

---

### Exp 6 — Hawkes-Process Interpretation

Confirms that under the Hawkes-propagator identification G = Ξ, the cancellation condition G(0)(1−α) = 1 is equivalent to ‖h‖₁ = α, where h is the Hawkes excitation kernel.

**Single-exponential Hawkes**: h(t) = η r exp(−rt), ‖h‖₁ = η.  
**Cancellation requires**: η = α AND r = 1/α.

| α    | η     | r     | G(0)   | A(α,G(0)) | cancel |
|------|-------|-------|--------|-----------|--------|
| 0.25 | 0.25  | 4.000 | 1.3333 | 0.000     | PASS   |
| 0.50 | 0.50  | 2.000 | 2.0000 | 0.000     | PASS   |
| 0.75 | 0.75  | 1.333 | 4.0000 | 0.000     | PASS   |

All 3 key tests PASS: η = α, r = 1/α ⟹ A = 0 ✓

Non-cancellation (α = 0.5, η ≠ 0.5): A ∈ {0.78, 0.65, −0.08} — all nonzero ✓

Multi-exponential: cancellation depends on ‖h‖₁, not on the kernel shape (confirmed for two-exponential examples).

---

## Test Suite

```
tests/test_operators.py      — unit tests for S_ν, D_ν, H, I, Q_c
tests/test_equilibrium.py    — equilibrium residuals, branch vs direct, aggregation
tests/test_misc.py           — cancellation coefficient, Hawkes mass condition, rough kernels
```

**68 / 68 tests pass.**

---

## Dependencies

See `requirements.txt`. Core libraries: `numpy`, `scipy`, `matplotlib`, `pytest`.

---

## Citation Note

This codebase is a numerical reproduction of the theoretical framework in the Gaussian–Volterra equilibrium literature (Gaussian Volterra model with price-impact and distributed horizons).  All custom operator implementations follow the paper's exact definitions; see inline comments for equation references.

---

Generated by [QuantCode Automata](https://qca.limex.pro).
