# rslmfit - *Composable nonlinear model fitting and optimization in pure Rust*
![License](https://img.shields.io/badge/license-GPL--3.0-blue.svg) ![Rust](https://img.shields.io/badge/rust-edition_2024-orange.svg) ![Autodiff](https://img.shields.io/badge/autodiff-Dual_%2B_Jet2-green.svg) ![Zero-Alloc](https://img.shields.io/badge/tape-zero--alloc-blue.svg)

Copyright (c) 2026 Malte Axner

`rslmfit` is a free, open-source, `lmfit`-inspired general-purpose nonlinear model-fitting and optimization library written in pure Rust. It combines composable algebraic model expressions (`+`, `-`, `*`, `/`, `+=`, `Iterator::sum`), a zero-allocation compiled bytecode tape evaluator, built-in forward-mode automatic differentiation (`Dual` and `Jet2`), generalized likelihood objectives and Bayesian MAP priors, errors-in-variables Orthogonal Distance Regression (ODR), global multi-dataset Schur-complement fitting, eleven pluggable optimization backends, and full statistical inference (Huber–White sandwich covariances, Kaastra low-count Poisson GoF, influence diagnostics, model selection & cross-validation, bootstrap resampling, 1D/2D profile-likelihood regions, and Goodman–Weare MCMC).

- [rslmfit - *Composable nonlinear model fitting and optimization in pure Rust*](#rslmfit---composable-nonlinear-model-fitting-and-optimization-in-pure-rust)
  - [Features](#features)
    - [Composable Models & Compiled Tape](#composable-models--compiled-tape)
    - [Built-in Model Catalog](#built-in-model-catalog)
    - [Optimization Backends](#optimization-backends)
    - [Statistical Inference](#statistical-inference)
    - [Cargo Features](#cargo-features)
  - [Installation](#installation)
  - [Quickstart](#quickstart)
  - [Documentation](#documentation)
  - [Licence](#licence)
  - [Acknowledgements \& Affiliation](#acknowledgements--affiliation)

## Features
- Composable algebraic `Model<X>` DAG over arbitrary domains (`f64`, `[f64; 2]`, or custom coordinate types via `MapDomain`), scalar arithmetic (`f64 op Model`), `FixedCurve<X>` templates, 1D numerical convolution (`Model::convolve` with exact analytical Jacobian), and coupled vector/complex responses (`MultiOutputModel<X, D>`, `ComplexModel<X>`)
- Zero-allocation compiled post-order bytecode tape (`CompiledModel`) with DAG common subexpression elimination (CSE) and reusable `EvalScratch` memory slab
- Typed (`ParamId`, `DerivedId`) and string (`&str`) parameter addressing with smooth box bounds, fixed parameters, linear ties, and autodiff nonlinear ties (`tie_expr!`), plus general nonlinear equality/inequality constraints (`Constraint`, `constraint_expr!`, `AugmentedLagrangian`)
- Forward-mode automatic differentiation (`Dual` for exact Jacobians, `Jet2` for exact second-order geodesic acceleration, extended `Scalar` math including `ln_gamma`/`digamma`/`atan2`/`hypot` and mixed `f64` arithmetic) plus `DualComponent` (`dual_component!`) and finite-difference `FdComponent` (Forward, Central, Ridders)
- Unweighted OLS fast path, weighted least squares, full-covariance Generalized Least Squares (`Weights::Covariance` Cholesky whitening), Triggs robust M-estimator losses (`SoftL1`, `Huber`, `Cauchy`, `Arctan`), and generalized likelihoods (`PoissonCash`, `StudentT`, `NegativeBinomial`, `Binomial`, `PoissonGaussianBg`, `CensoredNormal`)
- Composable Bayesian MAP `Prior`s (`Gaussian`, `SmoothnessL2` for penalized P-splines, `log_normal`, `half_normal`, `student_t`, `laplace`, `uniform`, and `Custom` / `prior_expr!`) integrated across all solvers with exact penalized `effective_dof`
- Exact Boggs–Byrd–Schnabel Orthogonal Distance Regression (`OdrBuilder`, `OdrMethod::ExactOdr` with full $2\times 2$ `cov_xy` error correlation and MAP priors) and iterative effective-variance errors-in-variables fitting (`OdrMethod::EffectiveVariance`)
- Global multi-dataset fitting (`GlobalFit`) with block-angular Schur-complement elimination, exact local parameter uncertainties, generalized objectives/priors/GLS, and parallel batch fitting (`fit_batch`, `fit_batch_heterogeneous`, `fit_batch_with_params`)
- Pluggable optimization backends: QR/SVD `TrustRegionLm` (with geodesic acceleration, optional `NL2SOL` large-residual curvature, iteration callbacks, early stopping, and `cost_history`), native Coleman–Li `Trf` (with active-bound covariance projection), `VarPro` (with GLS, quadratic priors, and BVLS bounds), `PoissonFisher`, matrix-free `SparseLm` (with CSR distance-2 column graph coloring), `Lbfgs`, `LbfgsB`, `NelderMead`, `DifferentialEvolution`, `MultiStart` (Sobol / Latin Hypercube), and `BasinHopping`
- Full post-fit inference: `Display` reports, serializable `FitSummary`, equilibrated SVD and HC0–HC3 Huber–White sandwich covariances (`SandwichKind`), cross-component autodiff `eval_derived`, Kaastra (2017) low-count Poisson GoF, leverage / Cook's distance / Durbin–Watson / runs / Anderson–Darling `diagnostics`, `compare_models` (Akaike/BIC weights) & `cross_validate` ($k$-fold / LOO-CV), parallel `bootstrap` (Pairs, Residual, Wild, ParametricNormal, ParametricPoisson + BCa intervals), 1D/2D profile-likelihood scans, and Goodman–Weare affine-invariant `EnsembleSampler` MCMC (with Jeffreys $\sigma$-marginalization and `McmcChain::eval_derived`)

### Composable Models & Compiled Tape
Leaf components implement `Component<X>` and combine directly with standard Rust operators (`p1 + p2 + bkg`, `env * (p1 + p2)`), dynamic mutation (`model += peak`), or `Iterator::sum()`. Calling `Model::compile` flattens the expression DAG and resolves parameter bounds and tie dependencies in topological order into a `Send + Sync` `CompiledModel<X>` tape so solver inner loops perform zero heap allocations.

### Built-in Model Catalog
| Module | Components |
|---|---|
| `models::gaussian` | `Gaussian`, `SplitGaussian`, `SkewedGaussian`, `Gaussian2D` |
| `models::lorentzian` | `Lorentzian`, `PseudoVoigt` |
| `models::voigt` | `Voigt` (exact Faddeeva profile) |
| `models::bortel` | `Bortel` (low-energy exponentially modified Gaussian) |
| `models::step` | `ErfcStep`, `LogisticStep` |
| `models::polynomial` | `Constant`, `Linear`, `Quadratic`, `Polynomial`, `Chebyshev` |
| `models::spline` | `BSpline` (arbitrary-degree Cox–de Boor B-splines & penalized P-splines) |
| `models::periodic` | `Sine`, `DampedSine` |
| `models::physics` | `Exponential`, `BiExponential`, `PowerLaw`, `LogPolynomial`, `ResolutionCurve` |
| `models::spectroscopy` | `DoniachSunjic`, `Fano`, `PearsonVII`, `StudentsTPeak`, `Moffat`, `CrystalBall` |
| `models::kinetics` | `Hill`, `MichaelisMenten`, `StretchedExponential`, `Planck`, `FermiDirac`, `BoseEinstein` |

### Optimization Backends
| Solver | Objectives | Bounds / Ties | Derivatives | Best Use Case |
|---|---|---|---|---|
| `TrustRegionLm` | All objectives + MAP priors | Smooth bijection + ties | Direct QR/SVD + `Jet2` accel. + optional `NL2SOL` + callbacks/history | General-purpose default nonlinear least squares & MLE |
| `Trf` | All objectives + MAP priors | Native Coleman–Li reflective box bounds + ties | Exact Jacobian + active-bound covar projection | Exact active-set boundary solutions (e.g. $\theta_j = 0$) |
| `VarPro` | Least Squares (OLS/WLS/GLS) + quadratic priors | Smooth bijection + ties + BVLS linear bounds | Exact + thin-SVD projection | Multi-peak + polynomial/`BSpline` baseline models |
| `PoissonFisher` | Poisson Cash ($C$-stat) + priors | Smooth bijection + ties | Expected Fisher information | Low-count spectra (eliminates Neyman $\chi^2$ bias) |
| `SparseLm` | Least Squares + quadratic priors | Smooth bijection + ties | Matrix-free CSR Jacobi-PCG + column graph coloring | Large sparse / banded Jacobians ($p \gtrsim 200$) |
| `Lbfgs` | All objectives + MAP priors | Smooth bijection + ties | Exact gradient | High-dimensional smooth objectives ($O(m \cdot p)$) |
| `LbfgsB` | All objectives + MAP priors | Native projected box bounds + ties | Exact gradient | High-dimensional active-set bounded problems |
| `NelderMead` | All objectives + MAP priors | Smooth bijection + ties | Derivative-free | Non-smooth or noisy objectives |
| `DifferentialEvolution` | All objectives + MAP priors | Box bounds + ties | Derivative-free + local polish | Multimodal landscapes / poor initial guesses |
| `MultiStart` | Wraps any `Solver` | Sobol / Latin Hypercube starts | Uses inner solver | Parallel global exploration of multimodal models |
| `BasinHopping` | Wraps any `Solver` | Perturb + local polish + Metropolis | Uses inner solver | Escaping deep local minima on rugged landscapes |
| `AugmentedLagrangian` | Wraps any `Solver` | General nonlinear `Constraint`s | Exact `Dual` constraint Jacobians | Nonlinear equality & inequality constrained fits |

### Statistical Inference
Every solver returns a `FitReport<X>` (with `Display` formatting and a serializable `FitSummary` via `FitReport::summary`) containing converged parameters, marginal $1\sigma$ uncertainties, equilibrated thin-SVD covariance/correlation matrices, Huber–White sandwich covariance (`FitReport::sandwich_covariance`, `FitReport::sandwich_stderr`), condition number, delta-method derived quantities (including arbitrary cross-component expressions via `FitReport::eval_derived`), goodness-of-fit diagnostics ($\text{RSS}$, $\chi^2$, $\chi^2_\nu$, $p$-value, Kaastra 2017 low-count Poisson GoF via `FitReport::kaastra_gof`, $R^2$, $R^2_{\text{adj}}$, $\text{AIC}$, $\text{AICc}$, $\text{BIC}$), influence & residual diagnostics (`FitReport::diagnostics`: hat-matrix leverage, Studentized residuals, Cook's distance, Durbin–Watson, Wald–Wolfowitz runs test, Anderson–Darling $A^{*2}$), Student-$t$ / normal Wald CIs, nested-model $F$-tests (`FitReport::f_test`) and LRT (`FitReport::likelihood_ratio_test`), multi-model comparison (`compare_models`) and $k$-fold / LOO cross-validation (`cross_validate`), parallel bootstrap resampling (`FitReport::bootstrap`), pointwise confidence/prediction bands, 1D/2D profile-likelihood scans, and Goodman–Weare affine-invariant MCMC (`EnsembleSampler`).

### Cargo Features
| Feature | Default | Description |
|---|---|---|
| `parallel` | Yes | Parallelizes batch fitting, `DifferentialEvolution`, `MultiStart`, `cross_validate`, `FitReport::bootstrap`, `EnsembleSampler`, and `FitReport::profile_contour_grid` via `rayon` |
| `serde` | Yes | Enables `serde::Serialize` / `serde::Deserialize` on `Parameters`, `Tie`, `Objective`, `Weights`, `Loss`, `BatchConfig`, `FitSummary`, `DerivedValue`, `FTestResult`, `LrtResult`, `KaastraGof`, `FitDiagnostics`, `ModelComparison`, `CvReport`, `BootstrapResult`, `McmcChain`, `TerminationReason`, and confidence types |

## Installation
Requires a recent [Rust toolchain](https://rustup.rs/) (edition 2024).

Add `rslmfit` to your `Cargo.toml`:

```toml
[dependencies]
rslmfit = "0.2"
```

Or build and test from source:

```shell
git clone https://github.com/elongatedsquid/rslmfit.git
cd rslmfit/

# Run the test suite (including doctests)
cargo test

# Test without default features
cargo test --no-default-features
```

## Quickstart
Fit two Gaussian peaks with a shared width (`Tie::alias`) on top of a linear background:

```rust
use rslmfit::models::{Gaussian, Linear};
use rslmfit::{Loss, Tie, TrustRegionLm, Weights};

let p1 = Gaussian::new("p1_");
let p2 = Gaussian::new("p2_");
let bkg = Linear::new("bkg_");
let model = p1.clone() + p2.clone() + bkg.clone();

let x: Vec<f64> = (0..80).map(|i| 630.0 + i as f64).collect();
let y: Vec<f64> = x
    .iter()
    .map(|&xi| {
        let g1 = 500.0 * (-0.5 * ((xi - 661.7) / 2.2).powi(2)).exp();
        let g2 = 220.0 * (-0.5 * ((xi - 670.5) / 2.2).powi(2)).exp();
        g1 + g2 + 0.05 * xi + 10.0
    })
    .collect();

let mut params = model.make_params().unwrap();
params.set(p1.amplitude(), 400.0).unwrap();
params.set(p1.center(), 660.0).unwrap().bounds(650.0, 670.0).unwrap();
params.set(p1.sigma(), 3.0).unwrap().bounds(0.5, 10.0).unwrap();
params.set(p2.amplitude(), 180.0).unwrap();
params.set(p2.center(), 672.0).unwrap().bounds(665.0, 680.0).unwrap();
params.tie(p2.sigma(), Tie::alias(p1.sigma())).unwrap();
params.set(bkg.intercept(), 12.0).unwrap();

let report = model
    .fit(&params, &x, &y)
    .weights(Weights::Unweighted)
    .loss(Loss::Linear)
    .solver(TrustRegionLm::default())
    .run()
    .unwrap();

assert!(report.converged());
assert!((report.value(p1.center()).unwrap() - 661.7).abs() < 1e-6);
assert!((report.value(p2.sigma()).unwrap() - 2.2).abs() < 1e-6);
```

## Documentation
Full API documentation is available on [docs.rs/rslmfit](https://docs.rs/rslmfit) or can be built locally with:

```shell
cargo doc --no-deps --open
```

## Licence
`rslmfit` is licensed under the GPL-3.0-only license (see [LICENSE](LICENSE)).

## Acknowledgements & Affiliation
`rslmfit` originated as the nonlinear fitting engine of [LuRaCs](https://github.com/EBELU/LuRaCs) (*Lund University radiation computing suite*), developed in collaboration with the Department of Medical Radiation Physics at Lund University, Sweden.

### Third-Party Libraries
Built in pure Rust with [`nalgebra`](https://nalgebra.org/), [`statrs`](https://github.com/statrs-dev/statrs), [`libm`](https://github.com/rust-lang/libm), [`thiserror`](https://github.com/dtolnay/thiserror), and optional [`rayon`](https://github.com/rayon-rs/rayon) and [`serde`](https://serde.rs/).
