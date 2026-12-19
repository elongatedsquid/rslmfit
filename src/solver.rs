//! Pluggable [`Solver<X>`] trait and fluent [`FitBuilder`] API.

use std::fmt;
use std::sync::Arc;

use nalgebra::DMatrix;

use crate::error::{FitError, Result};
use crate::expr::Model;
use crate::objective::{Loss, Objective, ResolvedWeights, Weights};
use crate::params::Parameters;
use crate::prior::Prior;
use crate::report::FitReport;
use crate::solvers::{PoissonFisher, TrustRegionLm};
use crate::tape::{CompiledModel, EvalScratch};

/// Per-iteration solver state passed to a user-supplied iteration callback.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IterationInfo {
    /// 1-based outer iteration index.
    pub iter: usize,
    /// Current total objective cost (data + priors).
    pub cost: f64,
    /// Current scaled gradient cosine-norm.
    pub grad_norm: f64,
    /// Current trust-region / Levenberg-Marquardt damping parameter $\lambda$.
    pub lambda: f64,
    /// Cumulative objective evaluations performed so far.
    pub nfev: usize,
}

/// Action returned by a user-supplied solver iteration callback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CallbackAction {
    /// Continue optimizing.
    Continue,
    /// Stop optimization immediately and return the current iterate with
    /// [`TerminationReason::UserStopped`](crate::report::TerminationReason::UserStopped).
    Stop,
}

/// Thread-safe per-iteration observer / early-stopping callback type shared across all solvers.
pub type IterationCallback = Arc<dyn Fn(&IterationInfo) -> CallbackAction + Send + Sync>;

/// Thread-safe progress / early-cancellation callback invoked with the completed step or
/// replicate count (`1..=total`) by [`FitReport::bootstrap`](crate::report::FitReport::bootstrap),
/// [`EnsembleSampler`](crate::mcmc::EnsembleSampler), and [`NutsSampler`](crate::nuts::NutsSampler).
pub type ProgressCallback = Arc<dyn Fn(usize) -> CallbackAction + Send + Sync>;

/// Configuration passed into any [`Solver<X>`] implementation.
#[derive(Clone)]
pub struct FitProblem<'a, X: Copy + Send + Sync + 'static> {
    /// Domain coordinates slice.
    pub x: &'a [X],
    /// Observed response values (same length as `x`).
    pub y: &'a [f64],
    /// Optional precomputed square-root weights $\sqrt{w_i}$ (`None` for unweighted OLS or GLS).
    pub sqrt_weights: Option<&'a [f64]>,
    /// Optional lower Cholesky factor $L$ ($\Sigma_y = L L^T$) for Generalized Least Squares (GLS).
    pub cov_cholesky: Option<&'a DMatrix<f64>>,
    /// Robust M-estimator loss function applied to least-squares residuals.
    pub loss: Loss,
    /// Statistical objective to minimize.
    pub objective: Objective,
    /// Optional Bayesian log-priors / regularization penalties for MAP estimation.
    pub priors: &'a [Prior],
    /// Whether to scale the covariance matrix by $s^2 = \text{RSS}/\text{dof}$.
    pub scale_covar: bool,
    /// Optional per-iteration observer / early-stopping callback honored by all solvers.
    pub callback: Option<IterationCallback>,
    /// Whether to record per-iteration total objective cost in [`FitReport::cost_history`].
    pub record_history: bool,
}

impl<X: Copy + Send + Sync + 'static + fmt::Debug> fmt::Debug for FitProblem<'_, X> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FitProblem")
            .field("x", &self.x)
            .field("y", &self.y)
            .field("sqrt_weights", &self.sqrt_weights)
            .field("cov_cholesky", &self.cov_cholesky)
            .field("loss", &self.loss)
            .field("objective", &self.objective)
            .field("priors", &self.priors)
            .field("scale_covar", &self.scale_covar)
            .field("has_callback", &self.callback.is_some())
            .field("record_history", &self.record_history)
            .finish()
    }
}

/// Pluggable optimization backend operating on a [`CompiledModel<X>`] and
/// reusable [`EvalScratch`].
pub trait Solver<X: Copy + Send + Sync + 'static>: std::fmt::Debug + Send + Sync {
    /// Minimize the configured [`FitProblem`] over `compiled` using pre-allocated `scratch`
    /// and return a [`FitReport<X>`].
    fn solve(
        &self,
        compiled: &CompiledModel<X>,
        problem: &FitProblem<'_, X>,
        scratch: &mut EvalScratch,
    ) -> Result<FitReport<X>>;
}

/// Fluent builder returned by [`Model::fit`].
pub struct FitBuilder<'a, X: Copy + Send + Sync + 'static = f64> {
    pub(crate) model: Model<X>,
    pub(crate) params: &'a Parameters,
    pub(crate) x: &'a [X],
    pub(crate) y: &'a [f64],
    pub(crate) weights: Weights,
    pub(crate) loss: Loss,
    pub(crate) objective: Objective,
    pub(crate) priors: Vec<Prior>,
    pub(crate) scale_covar: Option<bool>,
    pub(crate) solver: Option<Box<dyn Solver<X>>>,
    pub(crate) callback: Option<IterationCallback>,
    pub(crate) record_history: bool,
}

impl<X: Copy + Send + Sync + 'static + fmt::Debug> fmt::Debug for FitBuilder<'_, X> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FitBuilder")
            .field("model", &self.model)
            .field("params", &self.params)
            .field("x", &self.x)
            .field("y", &self.y)
            .field("weights", &self.weights)
            .field("loss", &self.loss)
            .field("objective", &self.objective)
            .field("priors", &self.priors)
            .field("scale_covar", &self.scale_covar)
            .field("solver", &self.solver)
            .field("has_callback", &self.callback.is_some())
            .field("record_history", &self.record_history)
            .finish()
    }
}

impl<'a, X: Copy + Send + Sync + 'static> FitBuilder<'a, X> {
    /// Create a new [`FitBuilder`] for `model`, initial `params`, and data `(x, y)`.
    pub fn new(model: Model<X>, params: &'a Parameters, x: &'a [X], y: &'a [f64]) -> Self {
        Self {
            model,
            params,
            x,
            y,
            weights: Weights::Unweighted,
            loss: Loss::Linear,
            objective: Objective::LeastSquares,
            priors: Vec::new(),
            scale_covar: None,
            solver: None,
            callback: None,
            record_history: false,
        }
    }

    /// Set the residual weighting scheme (default: [`Weights::Unweighted`]).
    pub fn weights(mut self, weights: Weights) -> Self {
        self.weights = weights;
        self
    }

    /// Set the robust M-estimator loss function (default: [`Loss::Linear`]).
    pub const fn loss(mut self, loss: Loss) -> Self {
        self.loss = loss;
        self
    }

    /// Set the statistical objective (default: [`Objective::LeastSquares`]).
    pub fn objective(mut self, objective: Objective) -> Self {
        self.objective = objective;
        self
    }

    /// Attach a Bayesian log-prior or smoothness regularization penalty (MAP estimation).
    pub fn prior(mut self, prior: Prior) -> Self {
        self.priors.push(prior);
        self
    }

    /// Attach multiple Bayesian log-priors / regularization penalties.
    pub fn priors(mut self, priors: impl IntoIterator<Item = Prior>) -> Self {
        self.priors.extend(priors);
        self
    }

    /// Explicitly enable or disable covariance scaling by $s^2 = \text{RSS}/\text{dof}$.
    pub const fn scale_covar(mut self, scale: bool) -> Self {
        self.scale_covar = Some(scale);
        self
    }

    /// Select the [`Solver`] backend (defaults to [`TrustRegionLm`] for least squares
    /// and [`PoissonFisher`] for [`Objective::PoissonCash`]).
    pub fn solver(mut self, solver: impl Solver<X> + 'static) -> Self {
        self.solver = Some(Box::new(solver));
        self
    }

    /// Attach a per-iteration observer / early-stopping callback honored by any [`Solver`].
    pub fn callback<F>(mut self, callback: F) -> Self
    where
        F: Fn(&IterationInfo) -> CallbackAction + Send + Sync + 'static,
    {
        self.callback = Some(Arc::new(callback));
        self
    }

    /// Enable or disable recording per-iteration total objective cost in
    /// [`FitReport::cost_history`] regardless of which [`Solver`] is selected.
    pub const fn record_history(mut self, enabled: bool) -> Self {
        self.record_history = enabled;
        self
    }

    /// Compile the model, validate inputs, and run the configured solver.
    pub fn run(self) -> Result<FitReport<X>> {
        if self.x.len() != self.y.len() {
            return Err(FitError::LengthMismatch {
                field: "y",
                expected: self.x.len(),
                got: self.y.len(),
            });
        }
        if self.y.iter().any(|v| !v.is_finite()) {
            return Err(FitError::NonFiniteInput("y"));
        }
        self.loss.validate()?;
        if !self.loss.is_linear() && self.objective != Objective::LeastSquares {
            return Err(FitError::InvalidConfig(
                "non-linear robust Loss is only supported with Objective::LeastSquares",
            ));
        }
        self.objective.validate(self.y.len())?;
        if matches!(self.weights, Weights::Covariance(_))
            && !matches!(
                self.objective,
                Objective::LeastSquares | Objective::StudentT { .. }
            )
        {
            return Err(FitError::InvalidConfig(
                "Weights::Covariance is only supported with Objective::LeastSquares or Objective::StudentT",
            ));
        }

        let compiled = self.model.compile(self.params)?;
        for prior in &self.priors {
            prior.validate(compiled.mapping())?;
        }
        let n_free = compiled.n_free();
        if n_free == 0 {
            return Err(FitError::NoFreeParameters);
        }

        let resolved_w = self.weights.resolve_whitening(self.y)?;
        let n_active = match &resolved_w {
            ResolvedWeights::Diag(sw) => sw.iter().filter(|&&s| s > 0.0).count(),
            _ => self.y.len(),
        };
        let n_prior_terms = crate::prior::count_effective_prior_terms(&self.priors);
        if n_active + n_prior_terms < n_free {
            return Err(FitError::NotEnoughData {
                data_points: n_active,
                free_params: n_free,
            });
        }
        let (sqrt_weights, cov_cholesky) = match &resolved_w {
            ResolvedWeights::Unweighted => (None, None),
            ResolvedWeights::Diag(sw) => (Some(sw.as_slice()), None),
            ResolvedWeights::Cholesky(l) => (None, Some(l)),
        };
        let scale_covar = self.scale_covar.unwrap_or_else(|| {
            self.objective == Objective::LeastSquares && self.weights.default_scale_covar()
        });

        let problem = FitProblem {
            x: self.x,
            y: self.y,
            sqrt_weights,
            cov_cholesky,
            loss: self.loss,
            objective: self.objective.clone(),
            priors: &self.priors,
            scale_covar,
            callback: self.callback,
            record_history: self.record_history,
        };
        let mut scratch = EvalScratch::new(&compiled, self.x.len());
        let solver: Box<dyn Solver<X>> = self.solver.unwrap_or_else(|| match self.objective {
            Objective::PoissonCash | Objective::PoissonWStat { .. } => {
                Box::new(PoissonFisher::default())
            }
            _ => Box::new(TrustRegionLm::default()),
        });
        solver.solve(&compiled, &problem, &mut scratch)
    }

    /// Automatically optimize all attached [`Prior::SmoothnessL2`] penalty weights $\lambda_k > 0$
    /// using Generalized Fellner–Schall Restricted Maximum Likelihood (`REML`, Wood & Fasiolo 2017),
    /// Generalized Cross-Validation (`GCV`, Eilers & Marx 1996), or corrected `AICc`.
    ///
    /// Returns an [`crate::smoothing::AutoSmoothReport`] containing the converged [`FitReport`],
    /// the optimal penalty weights `lambdas`, the final criterion value, and the outer iteration count.
    pub fn fit_auto_smooth(
        self,
        config: &crate::smoothing::AutoSmoothConfig,
    ) -> Result<crate::smoothing::AutoSmoothReport<X>> {
        crate::smoothing::run_auto_smooth(self, config)
    }
}
