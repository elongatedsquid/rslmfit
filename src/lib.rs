//! # `rslmfit`
//!
//! Composable nonlinear model-fitting and optimization library in pure Rust
//! (`lmfit`-inspired), featuring a zero-allocation compiled bytecode tape
//! evaluator with DAG common subexpression elimination, built-in forward-mode
//! autodiff ([`Dual`] & [`Jet2`]), ODE and 1D/2D spatial PDE forward-sensitivity
//! integration ([`OdeComponent`], [`Pde1DComponent`], [`Pde2DComponent`]), 1D &
//! 2D FFT convolution / finite-bin integration / 2D PSF image restoration
//! ([`deconv2d`]), non-parametric Gaussian Processes / Universal Kriging /
//! `FITC` sparse GPs ([`GaussianProcess`]), exact Poisson Cash / Wachter–Cash
//! $W$-stat and generalized likelihood fitting, automatic REML/GCV/AICc
//! smoothing ([`FitBuilder::fit_auto_smooth`]), and nineteen pluggable
//! optimization backends.
//!
//! ## Architecture
//!
//! 1. **Compose**: Build a [`Model`] from 11 built-in [`models`] families
//!    (including 1D `BSpline` and 2D anisotropic `TensorBSpline2D`),
//!    Dormand–Prince or stiff `TR-BDF2` [`OdeComponent`] dynamical systems
//!    (`ode_component!`, [`OdeMethod`]), Rannacher Crank–Nicolson 1D and
//!    Peaceman–Rachford ADI 2D spatial PDEs ([`Pde1DComponent`],
//!    [`Pde2DComponent`], `pde_1d_component!`, `pde_2d_component!`),
//!    [`FixedGpComponent`] GP posteriors, [`baseline`] estimators
//!    ([`baseline::snip`], [`baseline::arpls`]), or custom [`Component`] /
//!    [`DualComponent`] / [`FdComponent`] / PCHIP [`FixedCurve`] leaves using
//!    standard Rust operators (`+`, `-`, `*`, `/`, `+=`, `Iterator::sum`, scalar
//!    ops, 1D & 2D quadrature or radix-2 FFT convolution [`Model::convolve`] /
//!    [`Model::convolve_grid`] / [`Model::convolve_2d`] /
//!    [`Model::convolve_grid_2d`], 1D & 2D finite-bin/pixel integration
//!    [`Model::integrate_bins`] / [`Model::integrate_bins_2d`], and coordinate
//!    warping [`Model::warp_x`]).
//! 2. **Parameterize**: Configure initial values, box bounds, fixed parameters,
//!    linear or differentiable nonlinear [`Tie`] constraints (`tie_expr!`),
//!    serializable MAP [`Prior`]s (`prior_expr!`), and general nonlinear
//!    [`Constraint`]s (`constraint_expr!`) in [`Parameters`].
//! 3. **Compile**: [`Model::compile`] flattens the expression DAG (with CSE) and
//!    tie graph into a `Send + Sync` [`CompiledModel`] bytecode tape paired with a
//!    reusable [`EvalScratch`] slab for zero-allocation hot-loop evaluation.
//! 4. **Optimize**: Solve via any [`Solver`] backend — [`TrustRegionLm`] (with
//!    geodesic acceleration, opt-in [`TrustRegionStep::MoreSorensen`] &
//!    [`TrustRegionScale`], Transtrum–Sethna Broyden updates, optional `NL2SOL`
//!    curvature, callbacks, and cost history), [`Trf`] (explicit Moré–Sorensen
//!    Coleman–Li trust-region reflective), [`Dogbox`] (rectangular $L_\infty$
//!    physical box-bound dogleg), [`CubicRegularization`] (Cartis–Gould–Toint
//!    ARC with saddle-point escape), [`VarPro`] (with GLS, quadratic priors,
//!    and O'Leary–Rust bounded covariance projection), [`PoissonFisher`]
//!    (`PoissonCash` & `PoissonWStat`), [`SparseLm`] (exact banded Cholesky,
//!    CSR Gram Cholesky fast path, CSR Jacobi-PCG & colored FD), [`NnlsLasso`]
//!    (FISTA + active-set Gauss–Newton sparse unmixing), [`Lbfgs`], [`LbfgsB`],
//!    [`NelderMead`], [`DfoLs`] (derivative-free trust-region Gauss–Newton),
//!    [`Sqp`] (Sequential Quadratic Programming for general nonlinear
//!    [`Constraint`]s), [`DifferentialEvolution`], [`CmaEs`], [`DualAnnealing`],
//!    [`BayesOpt`] (Matérn-5/2 GP surrogate with [`Acquisition`]), [`MultiStart`],
//!    [`BasinHopping`], or [`AugmentedLagrangian`] — or automatically select
//!    P-spline/GAM smoothing penalties via [`FitBuilder::fit_auto_smooth`].
//! 5. **Infer**: Inspect the returned [`FitReport`] for parameter values,
//!    equilibrated SVD and HC0–HC3 [`SandwichKind`] covariances, penalized
//!    effective degrees of freedom (`effective_dof`), delta-method
//!    [`DerivedValue`]s, Bonamente-corrected [`KaastraGof`], nested-model
//!    $F$-tests & LRT, prediction bands, bootstrap (including Wild & BCa),
//!    Venzon–Moolgavkar 1D/2D & derived-quantity profile-likelihood regions
//!    ([`FitReport::profile_confidence_interval`],
//!    [`FitReport::profile_derived_interval`]), Goodman–Weare [`EnsembleSampler`]
//!    MCMC, and dynamic [`NutsSampler`] Hamiltonian Monte Carlo.
//!
//! ## Cargo Features
//!
//! | Feature | Default | Description |
//! |---|---|---|
//! | `parallel` | Yes | Parallelizes batch fitting, [`GaussianProcess`] multi-start hyperparameter restarts, [`DifferentialEvolution`], [`CmaEs`], [`BayesOpt`], [`MultiStart`], [`cross_validate`], [`FitReport::bootstrap`], [`EnsembleSampler`], [`NutsSampler`], and [`FitReport::profile_contour_grid`] via `rayon` |
//! | `serde` | Yes | Enables `serde::Serialize` / `serde::Deserialize` on parameters, ties, priors, objectives, smoothing/sampler configs, and report/confidence structs |
//!
//! ## Example
//! ```
//! use rslmfit::models::{Gaussian, Linear};
//! use rslmfit::{Loss, Tie, TrustRegionLm, Weights};
//!
//! let p1 = Gaussian::new("p1_");
//! let p2 = Gaussian::new("p2_");
//! let bkg = Linear::new("bkg_");
//! let model = p1.clone() + p2.clone() + bkg.clone();
//!
//! let x: Vec<f64> = (0..80).map(|i| 630.0 + i as f64).collect();
//! let y: Vec<f64> = x
//!     .iter()
//!     .map(|&xi| {
//!         let g1 = 500.0 * (-0.5 * ((xi - 661.7) / 2.2).powi(2)).exp();
//!         let g2 = 220.0 * (-0.5 * ((xi - 670.5) / 2.2).powi(2)).exp();
//!         g1 + g2 + 0.05 * xi + 10.0
//!     })
//!     .collect();
//!
//! let mut params = model.make_params().unwrap();
//! params.set(p1.amplitude(), 400.0).unwrap();
//! params.set(p1.center(), 660.0).unwrap().bounds(650.0, 670.0).unwrap();
//! params.set(p1.sigma(), 3.0).unwrap().bounds(0.5, 10.0).unwrap();
//! params.set(p2.amplitude(), 180.0).unwrap();
//! params.set(p2.center(), 672.0).unwrap().bounds(665.0, 680.0).unwrap();
//! params.tie(p2.sigma(), Tie::alias(p1.sigma())).unwrap();
//! params.set(bkg.intercept(), 12.0).unwrap();
//!
//! let report = model
//!     .fit(&params, &x, &y)
//!     .weights(Weights::Unweighted)
//!     .loss(Loss::Linear)
//!     .solver(TrustRegionLm::default())
//!     .run()
//!     .unwrap();
//!
//! assert!(report.converged());
//! assert!((report.value(p1.center()).unwrap() - 661.7).abs() < 1e-6);
//! assert!((report.value(p2.sigma()).unwrap() - 2.2).abs() < 1e-6);
//! ```

#![allow(clippy::multiple_crate_versions)]

pub mod autodiff;
pub mod baseline;
pub mod batch;
pub mod bootstrap;
pub mod component;
pub mod confidence;
pub mod constraints;
pub mod deconv2d;
pub mod error;
pub mod expr;
pub mod global;
pub mod gp;
pub mod mcmc;
pub mod model_selection;
pub mod models;
pub mod multi_output;
pub mod nuts;
pub mod objective;
pub mod ode;
pub mod odr;
pub mod params;
pub mod pde;
pub mod prior;
pub mod report;
pub mod smoothing;
pub mod solver;
pub mod solvers;
pub mod special;
pub mod tape;

#[cfg(feature = "fuzz-internals")]
#[doc(hidden)]
#[path = "fuzz_internals.rs"]
pub mod __fuzz_internals;

pub use autodiff::{Dual, Jet2, Scalar};
pub use batch::BatchConfig;
pub use bootstrap::{BootstrapConfig, BootstrapMethod, BootstrapParamSummary, BootstrapResult};
pub use component::{
    AnalyticKernel, BoundDerivedSpec, Component, DerivedSpec, DualComponent, Extrapolation,
    FdComponent, FdMode, FixedCurve, MapDomain, ParamLinearity, ParamSpec,
};
pub use confidence::{ConfidenceContour2D, ProfileContourGrid2D, ProfileInterval, ProfileOptions};
pub use constraints::{AugmentedLagrangian, Constraint};
pub use deconv2d::{
    Deconv2DReport, EdgePadding, FistaDeconvConfig, RlDeconvConfig, fista_deconv_2d,
    richardson_lucy_2d, wiener_deconv_2d,
};
pub use error::{FitError, Result};
pub use expr::{BinaryOp, GaussOrder, Model, bin_intervals, bin_intervals_2d};
pub use global::{GlobalDataset, GlobalFit, GlobalFitReport};
pub use gp::{
    FittedGp, FixedGpComponent, GaussianProcess, GpApproximation, GpConfig, GpKernel, GpLooReport,
    GpMean, GpPoint, GpPrediction, SemiparametricGpReport,
};
pub use mcmc::{EnsembleSampler, McmcChain, McmcConfig, McmcParamSummary};
pub use model_selection::{
    CvConfig, CvReport, CvStrategy, ModelComparison, compare_models, cross_validate,
};
pub use multi_output::{ChannelPoint, ComplexModel, MultiOutputModel};
pub use nuts::{NutsConfig, NutsDiagnostics, NutsSampler};
pub use objective::{Loss, Objective, Weights};
pub use ode::{OdeComponent, OdeConfig, OdeMethod, OdeSystem};
pub use odr::{OdrBuilder, OdrMethod, OdrReport};
pub use params::{DerivedId, ParamId, ParamKey, ParamMapping, Parameter, Parameters, Tie};
pub use pde::{
    Pde1DComponent, Pde1DConfig, Pde1DSystem, Pde2DComponent, Pde2DConfig, Pde2DSystem, PdeBoundary,
};
pub use prior::{GridAxis, Prior};
pub use report::{
    DerivedValue, FTestResult, FitDiagnostics, FitReport, FitSummary, KaastraGof, LrtResult,
    SandwichKind, TerminationReason,
};
pub use smoothing::{AutoSmoothConfig, AutoSmoothReport, SmoothCriterion};
pub use solver::{
    CallbackAction, CovarianceMode, FitBuilder, FitProblem, IterationCallback, IterationInfo,
    ProgressCallback, Solver,
};
pub use solvers::{
    Acquisition, BasinHopping, BayesOpt, CmaEs, CubicRegularization, DfoLs, DifferentialEvolution,
    Dogbox, DualAnnealing, Lbfgs, LbfgsB, MultiStart, NelderMead, NnlsLasso, PoissonFisher,
    SamplingStrategy, SparseJacobian, SparseLm, Sqp, Trf, TrustRegionLm, TrustRegionScale,
    TrustRegionStep, VarPro,
};
pub use tape::{CompiledModel, EvalScratch};
