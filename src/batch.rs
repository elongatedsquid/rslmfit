//! Zero-allocation batch fitting across many datasets sharing a [`CompiledModel<X>`].
//!
//! When the `parallel` Cargo feature is enabled (default), worker threads reuse
//! one thread-local [`EvalScratch`] via `rayon::iter::ParallelIterator::map_init`,
//! avoiding per-fit heap allocations and lock contention.

use crate::error::{FitError, Result};
use crate::expr::Model;
use crate::objective::{Loss, Objective, ResolvedWeights, Weights};
use crate::params::Parameters;
use crate::prior::Prior;
use crate::report::FitReport;
use crate::solver::{CovarianceMode, FitProblem, Solver, apply_covariance_mode};
use crate::tape::{CompiledModel, EvalScratch};

/// Configuration for batch-fitting many `y` slices sharing a common `x` grid.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BatchConfig {
    /// Robust M-estimator loss function applied to least-squares residuals.
    pub loss: Loss,
    /// Statistical objective minimized for each dataset in the batch.
    pub objective: Objective,
    /// Optional Bayesian log-priors / regularization penalties applied to each fit.
    #[cfg_attr(feature = "serde", serde(default))]
    pub priors: Vec<Prior>,
    /// Override covariance scaling (`None` uses the weighting scheme's default:
    /// `true` for unweighted OLS, `false` when explicit weights/sigmas are supplied).
    pub scale_covar: Option<bool>,
    /// Whether to record per-iteration total objective cost in each [`FitReport::cost_history`].
    #[cfg_attr(feature = "serde", serde(default))]
    pub record_history: bool,
    /// How uncertainties treat parameters at a box bound (see [`CovarianceMode`]).
    /// [`CovarianceMode::Unconstrained`] rebuilds a bound-free tape per fit, which
    /// allocates; use [`CovarianceMode::Conditional`] for allocation-free batches.
    #[cfg_attr(feature = "serde", serde(default))]
    pub covariance_mode: CovarianceMode,
}

impl Default for BatchConfig {
    fn default() -> Self {
        Self {
            loss: Loss::Linear,
            objective: Objective::LeastSquares,
            priors: Vec::new(),
            scale_covar: None,
            record_history: false,
            covariance_mode: CovarianceMode::default(),
        }
    }
}

fn validate_batch_item<X: Copy + Send + Sync + 'static>(
    compiled: &CompiledModel<X>,
    x_len: usize,
    y: &[f64],
    weights: &Weights,
    config: &BatchConfig,
) -> Result<()> {
    if x_len != y.len() {
        return Err(FitError::LengthMismatch {
            field: "y",
            expected: x_len,
            got: y.len(),
        });
    }
    if y.iter().any(|v| !v.is_finite()) {
        return Err(FitError::NonFiniteInput("y"));
    }
    config.loss.validate()?;
    if !config.loss.is_linear() && config.objective != Objective::LeastSquares {
        return Err(FitError::InvalidConfig(
            "non-linear robust Loss is only supported with Objective::LeastSquares",
        ));
    }
    config.objective.validate(y.len())?;
    if matches!(weights, Weights::Covariance(_))
        && !matches!(
            config.objective,
            Objective::LeastSquares | Objective::StudentT { .. }
        )
    {
        return Err(FitError::InvalidConfig(
            "Weights::Covariance is only supported with Objective::LeastSquares or Objective::StudentT",
        ));
    }
    for prior in &config.priors {
        prior.validate(compiled.mapping())?;
    }
    Ok(())
}

impl<X: Copy + Send + Sync + 'static> CompiledModel<X> {
    /// Fit this compiled model to a slice of independent datasets `(y_k, weights_k)`
    /// sharing the same domain `x`.
    ///
    /// # Example
    /// ```
    /// use rslmfit::models::Linear;
    /// use rslmfit::{BatchConfig, Model, TrustRegionLm, Weights};
    ///
    /// let line = Linear::new("l_");
    /// let model = Model::leaf(line.clone());
    /// let params = model.make_params().unwrap();
    /// let compiled = model.compile(&params).unwrap();
    ///
    /// let x = [0.0, 1.0, 2.0, 3.0];
    /// let y1 = [1.0, 3.0, 5.0, 7.0];
    /// let y2 = [2.0, 2.5, 3.0, 3.5];
    /// let datasets = [(&y1[..], Weights::Unweighted), (&y2[..], Weights::Unweighted)];
    ///
    /// let reports = compiled.fit_batch(
    ///     &TrustRegionLm::default(),
    ///     &x,
    ///     &datasets,
    ///     &BatchConfig::default(),
    /// );
    /// assert!((reports[0].as_ref().unwrap().value(line.slope()).unwrap() - 2.0).abs() < 1e-8);
    /// assert!((reports[1].as_ref().unwrap().value(line.slope()).unwrap() - 0.5).abs() < 1e-8);
    /// ```
    pub fn fit_batch<S: Solver<X>>(
        &self,
        solver: &S,
        x: &[X],
        datasets: &[(&[f64], Weights)],
        config: &BatchConfig,
    ) -> Vec<Result<FitReport<X>>> {
        let solve_one =
            |scratch: &mut EvalScratch, (y, weights): &(&[f64], Weights)| -> Result<FitReport<X>> {
                validate_batch_item(self, x.len(), y, weights, config)?;
                let resolved_w = weights.resolve_whitening(y)?;
                let (sqrt_weights, cov_cholesky) = match &resolved_w {
                    ResolvedWeights::Unweighted => (None, None),
                    ResolvedWeights::Diag(sw) => (Some(sw.as_slice()), None),
                    ResolvedWeights::Cholesky(l) => (None, Some(l)),
                };
                let scale_covar = config.scale_covar.unwrap_or_else(|| {
                    config.objective == Objective::LeastSquares && weights.default_scale_covar()
                });
                let problem = FitProblem {
                    x,
                    y,
                    sqrt_weights,
                    cov_cholesky,
                    loss: config.loss,
                    objective: config.objective.clone(),
                    priors: &config.priors,
                    scale_covar,
                    callback: None,
                    record_history: config.record_history,
                };
                let report = solver.solve(self, &problem, scratch)?;
                Ok(apply_covariance_mode(
                    solver,
                    report,
                    &problem,
                    config.covariance_mode,
                ))
            };

        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            datasets
                .par_iter()
                .map_init(|| EvalScratch::new(self, x.len()), solve_one)
                .collect()
        }

        #[cfg(not(feature = "parallel"))]
        {
            let mut scratch = EvalScratch::new(self, x.len());
            datasets
                .iter()
                .map(|ds| solve_one(&mut scratch, ds))
                .collect()
        }
    }

    /// Fit this compiled model to a slice of independent datasets `(x_k, y_k, weights_k)`
    /// that may each have their own domain coordinates and length.
    pub fn fit_batch_heterogeneous<S: Solver<X>>(
        &self,
        solver: &S,
        datasets: &[(&[X], &[f64], Weights)],
        config: &BatchConfig,
    ) -> Vec<Result<FitReport<X>>> {
        let max_len = datasets
            .iter()
            .map(|(xk, _, _)| xk.len())
            .max()
            .unwrap_or(0);
        let solve_one = |scratch: &mut EvalScratch,
                         (xk, yk, weights): &(&[X], &[f64], Weights)|
         -> Result<FitReport<X>> {
            validate_batch_item(self, xk.len(), yk, weights, config)?;
            let resolved_w = weights.resolve_whitening(yk)?;
            let (sqrt_weights, cov_cholesky) = match &resolved_w {
                ResolvedWeights::Unweighted => (None, None),
                ResolvedWeights::Diag(sw) => (Some(sw.as_slice()), None),
                ResolvedWeights::Cholesky(l) => (None, Some(l)),
            };
            let scale_covar = config.scale_covar.unwrap_or_else(|| {
                config.objective == Objective::LeastSquares && weights.default_scale_covar()
            });
            let problem = FitProblem {
                x: xk,
                y: yk,
                sqrt_weights,
                cov_cholesky,
                loss: config.loss,
                objective: config.objective.clone(),
                priors: &config.priors,
                scale_covar,
                callback: None,
                record_history: config.record_history,
            };
            let report = solver.solve(self, &problem, scratch)?;
            Ok(apply_covariance_mode(
                solver,
                report,
                &problem,
                config.covariance_mode,
            ))
        };

        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            datasets
                .par_iter()
                .map_init(|| EvalScratch::new(self, max_len), solve_one)
                .collect()
        }

        #[cfg(not(feature = "parallel"))]
        {
            let mut scratch = EvalScratch::new(self, max_len);
            datasets
                .iter()
                .map(|ds| solve_one(&mut scratch, ds))
                .collect()
        }
    }
}

impl<X: Copy + Send + Sync + 'static> Model<X> {
    /// Fit this model across independent datasets `(x_k, y_k, weights_k, params_k)`
    /// where each dataset supplies its own domain coordinates and initial [`Parameters`].
    pub fn fit_batch_with_params<S: Solver<X>>(
        &self,
        solver: &S,
        datasets: &[(&[X], &[f64], Weights, &Parameters)],
        config: &BatchConfig,
    ) -> Vec<Result<FitReport<X>>> {
        let solve_one = |(xk, yk, weights, params): &(&[X], &[f64], Weights, &Parameters)| -> Result<FitReport<X>> {
            let compiled = self.compile(params)?;
            validate_batch_item(&compiled, xk.len(), yk, weights, config)?;
            let mut scratch = EvalScratch::new(&compiled, xk.len());
            let resolved_w = weights.resolve_whitening(yk)?;
            let (sqrt_weights, cov_cholesky) = match &resolved_w {
                ResolvedWeights::Unweighted => (None, None),
                ResolvedWeights::Diag(sw) => (Some(sw.as_slice()), None),
                ResolvedWeights::Cholesky(l) => (None, Some(l)),
            };
            let scale_covar = config.scale_covar.unwrap_or_else(|| {
                config.objective == Objective::LeastSquares && weights.default_scale_covar()
            });
            let problem = FitProblem {
                x: xk,
                y: yk,
                sqrt_weights,
                cov_cholesky,
                loss: config.loss,
                objective: config.objective.clone(),
                priors: &config.priors,
                scale_covar,
                callback: None,
                record_history: config.record_history,
            };
            let report = solver.solve(&compiled, &problem, &mut scratch)?;
            Ok(apply_covariance_mode(solver, report, &problem, config.covariance_mode))
        };

        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            datasets.par_iter().map(solve_one).collect()
        }

        #[cfg(not(feature = "parallel"))]
        {
            datasets.iter().map(solve_one).collect()
        }
    }
}
