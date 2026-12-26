# Seven New Optimization Backends for `rslmfit` v0.6.0

**Date:** 2026-12-26
**Target Release:** `rslmfit` v0.6.0
**Status:** Approved

## Intent & Why

With `TrustRegionLm` and explicit Moré–Sorensen `Trf` matching SciPy `trf` at ~150× faster speed, `rslmfit` covers classic dense/sparse NLLS, bounded NLLS, VarPro, Poisson Fisher, L1/NNLS, L-BFGS/L-BFGS-B, Nelder–Mead, DE, MultiStart, BasinHopping, and Augmented Lagrangian. Seven major modern optimization paradigms remain uncovered:

1. **`Dogbox`** (Voglis & Lagaris 2004): Rectangular $L_\infty$ trust-region dogleg — completes 3-for-3 parity with SciPy's `least_squares` backends (`lm`, `trf`, `dogbox`).
2. **`Arc`** (Cartis–Gould–Toint 2011): Adaptive Regularization with Cubics — escapes saddle points and flat plateaus using an exact cubic secular equation with optional DGW (`NL2SOL`) indefinite curvature.
3. **`DfoLs`** (Cartis & Roberts 2019/2023): Derivative-Free Trust-Region Gauss–Newton — builds linear residual-vector interpolation models over $p+1$ poised points and reuses `MoreSorensenFactor`, dramatically outperforming `NelderMead` on black-box/noisy/non-smooth NLLS.
4. **`Sqp`**: Sequential Quadratic Programming for general nonlinear `Constraint`s (`Eq`/`Leq`) — achieves quadratic local convergence via exact `Dual` constraint Jacobians and an $\ell_1$ merit line search, vs. linear convergence in `AugmentedLagrangian`.
5. **`CmaEs`** (Hansen 2016): Covariance Matrix Adaptation Evolution Strategy — gold-standard global optimizer for rotated, tightly correlated multimodal landscapes, with `rayon` parallel population evaluations and local polish.
6. **`DualAnnealing`** (Tsallis & Stariolo 1996 / Xiang et al. 1997): Generalized Simulated Annealing with heavy-tailed Cauchy–Lorentz visiting distribution, fast cooling/re-annealing, and local polish (SciPy `dual_annealing` parity).
7. **`BayesOpt`**: Gaussian-Process surrogate Bayesian Optimization (Matérn-5/2 surrogate + Expected Improvement / LCB acquisition + local polish) for expensive ODE/PDE/simulation fits requiring minimal function evaluations.

## Constraints

- Rust 2024 edition, zero new crate dependencies (`nalgebra`, `statrs`, `libm`, optional `rayon` & `serde` only).
- Strict lint compliance (`cargo clippy --workspace --all-targets --all-features -- -D warnings`, `--no-default-features`, `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features`).
- All 7 solvers implement `Solver<X>`, support `problem.callback`, `problem.record_history`, all `Objective`s / `Loss`es / `Weights` / `Prior`s (except where noted, e.g. `Sqp` adds `Vec<Constraint>`), and never panic or emit `NaN` on adversarial inputs.
- Full fuzz-harness coverage (`crates/rslmfit-fuzz-harnesses` `t08_solvers_smoothing` + `t02_serde_wire`), `zero_alloc_stress` 18/18 `STRICT=0` preservation, `bench_rslmfit` validation benchmarks, and synced Mermaid architecture maps.
