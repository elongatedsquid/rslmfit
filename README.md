# rslmfit - *Composable nonlinear model fitting and optimization in pure Rust*
![License](https://img.shields.io/badge/license-GPL--3.0-blue.svg) ![Rust](https://img.shields.io/badge/rust-edition_2024-orange.svg) ![Autodiff](https://img.shields.io/badge/autodiff-Dual_%2B_Jet2-green.svg) ![Zero-Alloc](https://img.shields.io/badge/tape-zero--alloc-blue.svg)

Copyright (c) 2026 Malte Axner

`rslmfit` is a free, open-source, `lmfit`-inspired general-purpose nonlinear model-fitting and optimization library written in pure Rust. It combines composable algebraic model expressions (`+`, `-`, `*`, `/`, `+=`, `Iterator::sum`), a zero-allocation compiled bytecode tape evaluator, built-in forward-mode automatic differentiation (`Dual` and `Jet2`), Dormand–Prince & stiff `TR-BDF2` ODE and 1D/2D spatial reaction–diffusion–advection PDE forward-sensitivity components (`OdeComponent`, `Pde1DComponent`, `Pde2DComponent`), 1D & 2D FFT PSF convolution, 1D/2D Gauss–Legendre bin/pixel integration, 2D PSF image deconvolution (`richardson_lucy_2d`, `fista_deconv_2d`, `wiener_deconv_2d`), non-parametric Gaussian Processes / ARD Universal Kriging / `FITC` sparse GPs / Kennedy–O'Hagan semiparametric calibration (`GaussianProcess`), generalized likelihood objectives (including low-count Poisson Cash $C$-stat and background-profiled Wachter–Cash $W$-stat), automatic 1D & 2D anisotropic Fellner–Schall REML / GCV / AICc smoothing (`fit_auto_smooth`), errors-in-variables Orthogonal Distance Regression (ODR), global multi-dataset Schur-complement fitting, nineteen pluggable optimization backends, and full statistical inference.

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
- Composable algebraic `Model<X>` DAG over arbitrary domains (`f64`, `[f64; 2]`, `[f64; 3]`, or custom coordinate types via `MapDomain`), scalar arithmetic (`f64 op Model`), monotone PCHIP `FixedCurve<X>` templates (`FixedCurve::from_xy`), 1D & 2D quadrature and radix-2 FFT convolution (`Model::convolve`, `Model::convolve_grid`, `Model::convolve_2d`, `Model::convolve_grid_2d`) with exact `Dual`/`Jet2` derivatives and `VarPro` linearity preservation, 1D & 2D Baker–Cousins Gauss–Legendre finite-bin/pixel integration (`Model::integrate_bins`, `Model::integrate_bin_edges`, `Model::integrate_bins_2d`, `Model::integrate_bin_edges_2d`), parametric coordinate warping (`Model::warp_x`), Dormand–Prince 5(4) & stiff `TR-BDF2` ODE trajectory components (`OdeComponent`, `ode_component!`), 1D Crank–Nicolson & 2D Peaceman–Rachford ADI spatial PDE components (`Pde1DComponent`, `Pde2DComponent`, `pde_1d_component!`, `pde_2d_component!`), non-parametric spectroscopic baseline estimators (`baseline::snip`, `baseline::arpls`, `BSpline::guess_baseline`), 2D FFT PSF image deconvolution (`richardson_lucy_2d` RL/RL-TV with Biggs–Andrews acceleration, `fista_deconv_2d` $L_1$/TV, `wiener_deconv_2d`), non-parametric Gaussian Processes / Universal Kriging / `FITC` sparse GPs (`GaussianProcess`, `FixedGpComponent`, `Model::fit_gp_semiparametric`), and coupled vector/complex responses (`MultiOutputModel<X, D>`, `ComplexModel<X>`)
- Zero-allocation compiled post-order bytecode tape (`CompiledModel`) with $O(|V_{\text{DAG}}|)$ memoized traversal, DAG common subexpression elimination (CSE), and reusable `EvalScratch` memory slab
- Typed (`ParamId`, `DerivedId`), `ParamSpec::owned`, and string (`&str`) parameter addressing with smooth box bounds, fixed parameters, linear ties, and autodiff nonlinear ties (`tie_expr!` with runtime captures), plus general nonlinear equality/inequality constraints (`Constraint`, `constraint_expr!` with runtime captures, `AugmentedLagrangian` with active-constraint rank DOF & covariance projection)
- Forward-mode automatic differentiation (`Dual` for exact Jacobians, `Jet2` for exact second-order geodesic acceleration, IEEE-754-safe extended `Scalar` math including `ln_gamma`/`digamma`/`atan2`/`hypot` and mixed `f64` arithmetic) plus `DualComponent` (`dual_component!`) and finite-difference `FdComponent` (Forward, Central, Ridders)
- Unweighted OLS fast path, weighted least squares, full-covariance Generalized Least Squares (`Weights::Covariance` Cholesky whitening), Triggs robust M-estimator losses (`SoftL1`, `Huber`, `Cauchy`, `Arctan`), and generalized likelihoods (`PoissonCash`, background-marginalized `PoissonWStat`, `StudentT`, `NegativeBinomial`, `Binomial`, `PoissonGaussianBg`, `CensoredNormal`)
- Serializable Bayesian MAP `Prior`s (`Gaussian`, `HalfNormal`, `LogNormal`, `StudentT`, `Laplace`, `Uniform`, 1D `SmoothnessL2` and 2D anisotropic `SmoothnessGrid2D` for penalized P-splines, and `Custom` / `prior_expr!`) integrated across all solvers with exact continuous penalized `effective_dof`, plus automatic multi-penalty smoothing selection (`FitBuilder::fit_auto_smooth`: Wood–Fasiolo Fellner–Schall REML, GCV, and Hurvich–Simonoff–Tsai AICc)
- Exact Boggs–Byrd–Schnabel Orthogonal Distance Regression (`OdrBuilder`, `OdrMethod::ExactOdr` with full $2\times 2$ `cov_xy` error correlation, 2D Mahalanobis robust covariance, and MAP priors) and iterative effective-variance errors-in-variables fitting (`OdrMethod::EffectiveVariance`)
- Global multi-dataset fitting (`GlobalFit`) with block-angular Schur-complement elimination, per-dataset local priors (`add_dataset_with_priors`), exact local parameter uncertainties, generalized objectives/GLS, universal iteration callbacks & cost history, and parallel batch fitting (`fit_batch`, `fit_batch_heterogeneous`, `fit_batch_with_params`)
- Pluggable optimization backends: QR/SVD `TrustRegionLm` (with GLS/prior geodesic acceleration, physical-unit Moré scaling, KKT active-bound projection, PSD bound-transform curvature, opt-in explicit Moré–Sorensen trust-region radius & `TrustRegionScale`, Transtrum–Sethna Broyden rank-1 updates, optional `NL2SOL` curvature, universal callbacks, and `cost_history`), native Coleman–Li `Trf` (explicit Moré–Sorensen equilibrated Chan R-SVD trust-region radius, `dnrm2` overflow-free norm scaling, `Jet2` boundary geodesic acceleration, `TrustRegionScale`, all priors & active-bound covariance projection), rectangular $L_\infty$ dogleg `Dogbox` (Voglis–Lagaris native physical box bounds with Cholesky-first Gauss–Newton steps), adaptive cubic regularization `CubicRegularization` (Cartis–Gould–Toint ARC with indefinite hard-case saddle-point escape and optional `NL2SOL` curvature), `VarPro` (with GLS, quadratic priors, and O'Leary–Rust bounded covariance projection), `PoissonFisher` (unsquared Chan R-SVD Fisher scoring for `PoissonCash` & `PoissonWStat`), zero-dense-allocation `SparseLm` (direct CSR assembly, `SparseJacobian::gram_matrix`, exact $O(p b^2)$ banded Cholesky, CSR Gram Cholesky fast path, Jacobi-PCG, and colored FD), FISTA + active-set Gauss–Newton `NnlsLasso` ($\ell_1$ / NNLS sparse dictionary unmixing), `Lbfgs`, `LbfgsB`, `NelderMead`, derivative-free Gauss–Newton `DfoLs` (Cartis–Roberts poised linear interpolation with Moré–Sorensen trust-region steps), Sequential Quadratic Programming `Sqp` (Powell-damped BFGS Lagrangian Hessian, active-set SVD KKT, $\ell_1$ merit line search with SOC & active-constraint covariance projection), `DifferentialEvolution`, rotation-invariant `CmaEs` (Hansen rank-1 + rank-$\mu$ covariance adaptation & CSA), Tsallis–Stariolo `DualAnnealing`, Gaussian-Process surrogate `BayesOpt` (`Acquisition::ExpectedImprovement` / `LowerConfidenceBound`), `MultiStart` (Sobol / Latin Hypercube), `BasinHopping`, and `AugmentedLagrangian`
- Full post-fit inference: `Display` reports, serializable `FitSummary`, equilibrated SVD and penalized-leverage HC0–HC3 Huber–White sandwich covariances (`SandwichKind`), cross-component autodiff `eval_derived`, Bonamente-corrected Kaastra (2017/2020) low-count Poisson GoF (`kaastra_gof`, `kaastra_gof_weighted`), penalized hat-matrix leverage / Cook's distance / Durbin–Watson / runs / Anderson–Darling `diagnostics`, `compare_models` (Akaike/BIC weights) & deviance-aware `cross_validate` ($k$-fold / LOO-CV), parallel `bootstrap` (Pairs, Residual, Wild, ParametricNormal, joint `(y*, B*)` ParametricPoisson + BCa intervals), Venzon–Moolgavkar 1D/2D & Chen–Jennrich derived-quantity profile-likelihood scans (`profile_confidence_interval`, `profile_derived_interval`), Goodman–Weare affine-invariant `EnsembleSampler` MCMC (`sample_report`), and dynamic Hoffman–Gelman / Betancourt `NutsSampler` HMC

### Composable Models & Compiled Tape
Leaf components implement `Component<X>` and combine directly with standard Rust operators (`p1 + p2 + bkg`, `env * (p1 + p2)`), dynamic mutation (`model += peak`), `Iterator::sum()`, instrument response convolution (`signal.convolve(irf, half_width, n_steps)` or FFT-accelerated `signal.convolve_grid(irf, half_width, dx)`), finite-bin integration (`model.integrate_bins(&edges, GaussOrder::Five)`), or parametric coordinate warping (`model.warp_x(calib)`). Calling `Model::compile` flattens the expression DAG and resolves parameter bounds and tie dependencies in topological order into a `Send + Sync` `CompiledModel<X>` tape so solver inner loops perform zero heap allocations.

### Built-in Model Catalog
| Module | Components |
|---|---|
| `models::gaussian` | `Gaussian`, `SplitGaussian`, `SkewedGaussian`, `Gaussian2D` |
| `models::lorentzian` | `Lorentzian`, `PseudoVoigt` |
| `models::voigt` | `Voigt` (exact Faddeeva profile) |
| `models::bortel` | `Bortel` (low-energy exponentially modified Gaussian) |
| `models::step` | `ErfcStep`, `LogisticStep` |
| `models::polynomial` | `Constant`, `Linear`, `Quadratic`, `Polynomial`, `Chebyshev` |
| `models::spline` | `BSpline` (1D Cox–de Boor B-splines, `BoundaryMode`, `guess_baseline`, & P-splines) and `TensorBSpline2D` (2D anisotropic tensor-product B-splines & 2D P-splines via `Prior::SmoothnessGrid2D`) |
| `models::periodic` | `Sine`, `DampedSine` |
| `models::physics` | `Exponential`, `BiExponential`, `PowerLaw`, `LogPolynomial`, `ResolutionCurve` |
| `models::spectroscopy` | `DoniachSunjic`, `Fano`, `PearsonVII`, `StudentsTPeak`, `Moffat`, `CrystalBall`, `Hypermet` (Phillips–Marlow HPGe/Si(Li) photopeak), `BilateralHypermet` (two-sided HPGe photopeak with low-energy charge-trapping + high-energy pulse pile-up tails) |
| `models::kinetics` | `Hill`, `MichaelisMenten`, `StretchedExponential`, `Planck`, `FermiDirac`, `BoseEinstein` |
| `ode` | `OdeComponent` / `ode_component!` (`OdeMethod::Dopri5` adaptive Dormand–Prince 5(4) & `OdeMethod::StiffTrBdf2` $L$-stable Hosea–Shampine `TR-BDF2` with simultaneous zero-alloc `Dual` & `Jet2` forward sensitivities, 1D & multi-compartment `ChannelPoint`) |
| `pde` | `Pde1DComponent` / `pde_1d_component!` (1D Rannacher Crank–Nicolson reaction–diffusion–advection) & `Pde2DComponent` / `pde_2d_component!` (2D Peaceman–Rachford ADI anisotropic reaction–diffusion–advection) with `Dirichlet`, `Neumann`, `Robin`, & `Periodic` BCs and exact `Dual` & `Jet2` sensitivities |
| `deconv2d` | `richardson_lucy_2d` (Poisson RL / Dey RL-TV + Biggs–Andrews acceleration), `fista_deconv_2d` (non-negative + $L_1$ + Huber-TV backtracking FISTA with adaptive restart), & `wiener_deconv_2d` (Hunt Laplacian-regularized FFT Wiener restoration) |
| `gp` | `GaussianProcess` ($D$-dimensional composable `GpKernel` algebra, Simple/Ordinary/Universal Kriging `GpMean`, exact Cholesky & Snelson–Ghahramani `FITC` sparse GPs with exact $O(N M^2)$ analytical gradients & parallel multi-start restarts, $O(N^2)$ `analytic_loo_cv`, `FixedGpComponent`, & Kennedy–O'Hagan `fit_semiparametric`) |
| `baseline` | `snip` (Ryan–Morháč LLS decreasing-window peak clipping) & `arpls` (Baek asymmetrically reweighted penalized least squares Whittaker baseline) |

### Optimization Backends
| Solver | Objectives | Bounds / Ties | Derivatives | Best Use Case |
|---|---|---|---|---|
| `TrustRegionLm` | All objectives + MAP priors | Smooth bijection + ties | Direct QR/SVD + `Jet2` accel. + Broyden updates + optional `NL2SOL` | General-purpose default nonlinear least squares & MLE |
| `Trf` | All objectives + MAP priors | Native Coleman–Li reflective box bounds + ties | Explicit Moré–Sorensen equilibrated Chan R-SVD/eigen trust-region + `dnrm2` norm + `Jet2` boundary geodesic accel. + `TrustRegionScale` + active-bound covar | Exact active-set boundary solutions & stretched-start NLLS |
| `Dogbox` | All objectives + MAP priors | Native rectangular $L_\infty$ physical box bounds + ties | Closed-form Cauchy–GN dogleg (Cholesky-first + SVD fallback) + active-bound covar projection | Fast box-constrained NLLS without secular-equation iterations |
| `CubicRegularization` | All objectives + MAP priors | Smooth bijection + ties | Exact ARC cubic secular solver + indefinite hard-case saddle escape + optional `NL2SOL` | Indefinite / saddle-point landscapes & large-residual NLLS |
| `VarPro` | Least Squares (OLS/WLS/GLS) + quadratic priors | Smooth bijection + ties + BVLS linear bounds | Exact + thin-SVD + O'Leary–Rust active-bound covar | Multi-peak + polynomial/`BSpline` baseline & `Hypermet` models |
| `PoissonFisher` | `PoissonCash` ($C$-stat) & `PoissonWStat` ($W$-stat) + priors | Smooth bijection + ties | Unsquared Chan R-SVD expected / Schur-profiled Fisher information (`solve_lambda`) | Low-count & On/Off spectra (eliminates Neyman $\chi^2$ bias) |
| `SparseLm` | All objectives + MAP priors | Smooth bijection + ties | Exact $O(p b^2)$ banded Cholesky, CSR Gram Cholesky fast path, & CSR Jacobi-PCG + colored FD | Large sparse / banded Jacobians ($p \gtrsim 50$) |
| `NnlsLasso` | All smooth objectives + MAP priors | Non-negative ($\theta_j \ge 0$) or unconstrained + $\ell_1$ penalty | Backtracking FISTA + adaptive restart + active-set Gauss–Newton | Sparse spectral/library unmixing & LASSO feature selection |
| `Lbfgs` | All objectives + MAP priors | Smooth bijection + ties | Exact gradient | High-dimensional smooth objectives ($O(m \cdot p)$) |
| `LbfgsB` | All objectives + MAP priors | Native projected box bounds + ties | Exact gradient | High-dimensional active-set bounded problems |
| `NelderMead` | All objectives + MAP priors | Smooth bijection + ties | Derivative-free | General non-smooth or noisy scalar objectives |
| `DfoLs` | Least Squares (OLS/WLS/GLS) + priors | Smooth bijection + ties | Derivative-free poised linear interpolation + Moré–Sorensen GN (`njev = 0` in opt) | Noisy or black-box residual-structured NLLS (much faster than simplex) |
| `Sqp` | All smooth objectives + MAP priors | General nonlinear `Constraint`s (`Eq` & `Leq`) | Exact `Dual` constraint Jacobians + Powell-damped BFGS + active-set SVD KKT + $\ell_1$ merit/SOC + active `q_rank` covar | Superlinear nonlinear equality & inequality constrained fits (5–10× faster than AL) |
| `DifferentialEvolution` | All objectives + MAP priors | Box bounds + ties | Derivative-free + local polish | Multimodal landscapes / poor initial guesses |
| `CmaEs` | All objectives + MAP priors | Smooth bijection + ties | Rank-1 + rank-$\mu$ covariance adaptation + CSA + `rayon` evals + local polish | Rotated, non-separable, ill-conditioned multimodal landscapes |
| `DualAnnealing` | All objectives + MAP priors | Box-aware latent reflection + ties | Tsallis–Stariolo heavy-tailed GSA + re-annealing + local polish | Rugged multimodal basins (`scipy.optimize.dual_annealing` equivalent) |
| `BayesOpt` | All objectives + MAP priors | Normalized physical box / latent search + ties | Matérn-5/2 GP surrogate (`EI` / `LCB` `Acquisition`) + multi-basin local polish | Expensive forward models (ODEs, PDEs, simulations) with tiny eval budgets |
| `MultiStart` | Wraps any `Solver` | Sobol / Latin Hypercube starts | Uses inner solver | Parallel global exploration of multimodal models |
| `BasinHopping` | Wraps any `Solver` | Perturb + local polish + Metropolis | Uses inner solver | Escaping deep local minima on rugged landscapes |
| `AugmentedLagrangian` | Wraps any `Solver` | General nonlinear `Constraint`s | Exact `Dual` constraint Jacobians + active `q_rank` covar | General constrained wrapper around any inner solver |

### Statistical Inference
Every solver returns a `FitReport<X>` (with `Display` formatting and a serializable `FitSummary` via `FitReport::summary`) containing converged parameters, marginal $1\sigma$ uncertainties, equilibrated thin-SVD covariance/correlation matrices, penalized-leverage Huber–White sandwich covariance (`FitReport::sandwich_covariance`, `FitReport::sandwich_stderr`), condition number, continuous penalized `effective_dof`, delta-method derived quantities (including arbitrary cross-component expressions via `FitReport::eval_derived`), goodness-of-fit diagnostics ($\text{RSS}$, $\chi^2$, $\chi^2_\nu$, $p$-value, Bonamente-corrected Kaastra low-count Poisson GoF via `FitReport::kaastra_gof` & `kaastra_gof_weighted`, $R^2$, $R^2_{\text{adj}}$, $\text{AIC}$, $\text{AICc}$, $\text{BIC}$), influence & residual diagnostics (`FitReport::diagnostics`: penalized hat-matrix leverage, Studentized residuals, Cook's distance, Durbin–Watson, Wald–Wolfowitz runs test, Anderson–Darling $A^{*2}$), Student-$t$ / normal Wald CIs, nested-model $F$-tests (`FitReport::f_test`) and LRT (`FitReport::likelihood_ratio_test`), multi-model comparison (`compare_models`) and $k$-fold / LOO cross-validation (`cross_validate`), parallel bootstrap resampling (`FitReport::bootstrap`), pointwise confidence/prediction bands, Venzon–Moolgavkar 1D/2D & Chen–Jennrich derived-quantity (`Tie` and `DerivedId`) profile-likelihood scans (`profile_confidence_interval`, `profile_derived_interval`, `profile_derived_spec_interval`, `profile_contour_grid`), cancellable Goodman–Weare affine-invariant MCMC (`EnsembleSampler`), and cancellable dynamic No-U-Turn Hamiltonian Monte Carlo (`NutsSampler`).

### Cargo Features
| Feature | Default | Description |
|---|---|---|
| `parallel` | Yes | Parallelizes batch fitting, `GaussianProcess` multi-start hyperparameter restarts, `DifferentialEvolution`, `CmaEs`, `BayesOpt`, `MultiStart`, `cross_validate`, `FitReport::bootstrap`, `EnsembleSampler`, `NutsSampler`, and `FitReport::profile_contour_grid` via `rayon` |
| `serde` | Yes | Enables `serde::Serialize` / `serde::Deserialize` on `Parameters`, `Tie`, `Prior` (built-in variants incl. `SmoothnessGrid2D`), `Objective`, `Weights`, `Loss`, `TrustRegionScale`, `TrustRegionStep`, `Acquisition`, `BatchConfig`, `AutoSmoothConfig`, `AutoSmoothReport`, `SmoothCriterion`, `OdeConfig`, `Pde1DConfig`, `Pde2DConfig`, `Deconv2DReport`, `EdgePadding`, `GpKernel`, `GpConfig`, `GpMean`, `GpApproximation`, `GpPrediction`, `GpLooReport`, `NutsConfig`, `NutsDiagnostics`, `FitSummary`, `DerivedValue`, `FTestResult`, `LrtResult`, `KaastraGof`, `FitDiagnostics`, `ModelComparison`, `CvReport`, `BootstrapResult`, `McmcChain`, `TerminationReason`, and confidence types |

## Installation
Requires a recent [Rust toolchain](https://rustup.rs/) (edition 2024).

Add `rslmfit` to your `Cargo.toml`:

```toml
[dependencies]
rslmfit = "0.6"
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
