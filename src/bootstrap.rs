//! Nonparametric and parametric bootstrap uncertainty estimation for [`FitReport`].
//!
//! Supports pairs (case) resampling, residual resampling, parametric Gaussian
//! resampling, and parametric Poisson resampling, parallelized via `rayon` when
//! the `parallel` feature is enabled.

use std::collections::BTreeMap;
use std::f64::consts::TAU;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use nalgebra::DMatrix;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};
use statrs::distribution::{ContinuousCDF, Normal};

use crate::confidence::nudge_exact_bound_free_params;
use crate::error::{FitError, Result};
use crate::model_selection::{subset_objective, subset_weights};
use crate::objective::{Loss, Objective, ResolvedWeights, Weights};
use crate::params::ParamKey;
use crate::prior::Prior;
use crate::report::FitReport;
use crate::solver::{CallbackAction, FitProblem, ProgressCallback, Solver};
use crate::solvers::common::POISSON_MODEL_FLOOR;
use crate::tape::EvalScratch;

/// Bootstrap resampling strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum BootstrapMethod {
    /// Resample `(x_i, y_i, w_i)` pairs with replacement (robust to heteroscedasticity).
    Pairs,
    /// Resample whitened active fitted residuals with replacement and add to $\hat{y}_i$.
    Residual,
    /// Wild (Rademacher $\pm 1$) fixed-design bootstrap: $y_i^* = \hat{y}_i + v_i r_i$
    /// with $v_i \in \{-1, +1\}$ equally likely (robust to heteroscedasticity on fixed grids).
    Wild,
    /// Draw synthetic Gaussian observations $y_i^* \sim \mathcal{N}(\hat{y}_i, \sigma_i^2)$.
    ParametricNormal,
    /// Draw synthetic Poisson counts $y_i^* \sim \text{Poisson}(\hat{y}_i)$.
    ParametricPoisson,
}

/// Configuration for [`FitReport::bootstrap`].
#[derive(Clone)]
pub struct BootstrapConfig {
    /// Number of bootstrap replicates (default: `200`).
    pub n_samples: usize,
    /// Resampling method (default: [`BootstrapMethod::Pairs`]).
    pub method: BootstrapMethod,
    /// Deterministic PRNG seed (default: `0x5EED_B007`).
    pub seed: u64,
    /// Nominal confidence interval coverage in `(0, 1)` (default: `0.95`).
    pub confidence: f64,
    /// Robust loss passed to each bootstrap refit (inherits [`FitReport::loss`] by default).
    pub loss: Loss,
    /// Optional MAP priors passed to each bootstrap refit (inherits [`FitReport::priors`] by default).
    pub priors: Vec<Prior>,
    /// When `true`, force `self.loss` even when `self.loss == Loss::Linear` instead of
    /// inheriting the [`FitReport`]'s fitted loss (set automatically by [`Self::with_loss`]).
    pub override_loss: bool,
    /// When `true`, force `self.priors` even when empty instead of inheriting the
    /// [`FitReport`]'s fitted priors (set automatically by [`Self::with_priors`]).
    pub override_priors: bool,
    /// Optional progress / early-cancellation callback invoked with the cumulative number of
    /// finished bootstrap replicates (`1..=n_samples`).
    pub callback: Option<ProgressCallback>,
}

impl fmt::Debug for BootstrapConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BootstrapConfig")
            .field("n_samples", &self.n_samples)
            .field("method", &self.method)
            .field("seed", &self.seed)
            .field("confidence", &self.confidence)
            .field("loss", &self.loss)
            .field("priors", &self.priors)
            .field("override_loss", &self.override_loss)
            .field("override_priors", &self.override_priors)
            .field("has_callback", &self.callback.is_some())
            .finish()
    }
}

impl Default for BootstrapConfig {
    fn default() -> Self {
        Self {
            n_samples: 200,
            method: BootstrapMethod::Pairs,
            seed: 0x5EED_B007,
            confidence: 0.95,
            loss: Loss::Linear,
            priors: Vec::new(),
            override_loss: false,
            override_priors: false,
            callback: None,
        }
    }
}

impl BootstrapConfig {
    /// Construct a [`BootstrapConfig`] explicitly pre-populated with `report`'s `loss` and `priors`.
    #[must_use]
    pub fn from_report<X: Copy + Send + Sync + 'static>(report: &FitReport<X>) -> Self {
        Self {
            loss: report.loss(),
            priors: report.priors().to_vec(),
            override_loss: true,
            override_priors: true,
            ..Self::default()
        }
    }

    /// Set the number of bootstrap replicates.
    #[must_use]
    pub const fn with_n_samples(mut self, n_samples: usize) -> Self {
        self.n_samples = n_samples;
        self
    }

    /// Set the resampling method.
    #[must_use]
    pub const fn with_method(mut self, method: BootstrapMethod) -> Self {
        self.method = method;
        self
    }

    /// Set the PRNG seed.
    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Set the nominal confidence level in `(0, 1)`.
    #[must_use]
    pub const fn with_confidence(mut self, confidence: f64) -> Self {
        self.confidence = confidence;
        self
    }

    /// Set the loss function used for each refit.
    #[must_use]
    pub const fn with_loss(mut self, loss: Loss) -> Self {
        self.loss = loss;
        self.override_loss = true;
        self
    }

    /// Attach MAP priors to each refit.
    #[must_use]
    pub fn with_priors(mut self, priors: Vec<Prior>) -> Self {
        self.priors = priors;
        self.override_priors = true;
        self
    }

    /// Attach a progress / early-cancellation callback invoked after each replicate completes.
    #[must_use]
    pub fn with_callback<F>(mut self, callback: F) -> Self
    where
        F: Fn(usize) -> CallbackAction + Send + Sync + 'static,
    {
        self.callback = Some(Arc::new(callback));
        self
    }

    const fn effective_loss(&self, report_loss: Loss) -> Loss {
        if self.override_loss || !self.loss.is_linear() {
            self.loss
        } else {
            report_loss
        }
    }

    fn effective_priors<'a>(&'a self, report_priors: &'a [Prior]) -> &'a [Prior] {
        if self.override_priors || !self.priors.is_empty() {
            &self.priors
        } else {
            report_priors
        }
    }
}

/// Per-parameter empirical bootstrap summary.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct BootstrapParamSummary {
    /// Empirical mean across converged bootstrap draws.
    pub mean: f64,
    /// Empirical standard deviation across converged bootstrap draws.
    pub std: f64,
    /// Empirical median across converged bootstrap draws.
    pub median: f64,
    /// Lower percentile confidence bound.
    pub ci_lower: f64,
    /// Upper percentile confidence bound.
    pub ci_upper: f64,
    /// Bias-corrected (BC) lower confidence bound.
    pub bias_corrected_ci_lower: f64,
    /// Bias-corrected (BC) upper confidence bound.
    pub bias_corrected_ci_upper: f64,
}

/// Aggregated outcome of [`FitReport::bootstrap`].
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct BootstrapResult {
    /// Parameter names corresponding to columns of `samples` and `covariance`.
    pub param_names: Vec<String>,
    /// Matrix of converged bootstrap draws (`n_converged` rows × `n_params` columns).
    pub samples: Vec<Vec<f64>>,
    /// Per-parameter summary statistics keyed by parameter name.
    pub summaries: BTreeMap<String, BootstrapParamSummary>,
    /// Empirical parameter covariance matrix across converged draws.
    pub covariance: DMatrix<f64>,
    /// Total number of bootstrap replicates attempted.
    pub n_attempted: usize,
    /// Number of replicates that converged cleanly.
    pub n_converged: usize,
    /// Fraction `n_converged / n_attempted`.
    pub convergence_rate: f64,
    /// `true` if a user-supplied [`BootstrapConfig::callback`] stopped resampling early.
    #[cfg_attr(feature = "serde", serde(default))]
    pub stopped_early: bool,
}

impl BootstrapResult {
    /// Look up the bootstrap summary for parameter `key`.
    pub fn summary(&self, key: impl ParamKey) -> Result<BootstrapParamSummary> {
        let name = key.as_param_name();
        self.summaries
            .get(name)
            .copied()
            .ok_or_else(|| FitError::UnknownParameter(name.to_owned()))
    }
}

impl<X: Copy + Send + Sync + 'static> FitReport<X> {
    /// Estimate empirical parameter distributions, covariance, and percentile /
    /// bias-corrected confidence intervals by bootstrap resampling.
    ///
    /// Parallelized across replicates via `rayon` when the `parallel` feature is enabled.
    /// Each replicate uses a deterministic seed derived from `(config.seed, replicate_idx)`,
    /// guaranteeing identical results in serial and parallel builds.
    pub fn bootstrap<S: Solver<X> + Clone + Sync>(
        &self,
        x: &[X],
        y: &[f64],
        weights: &Weights,
        solver: &S,
        config: &BootstrapConfig,
    ) -> Result<BootstrapResult> {
        if x.len() != y.len() {
            return Err(FitError::LengthMismatch {
                field: "y",
                expected: x.len(),
                got: y.len(),
            });
        }
        if config.n_samples < 2 {
            return Err(FitError::InvalidConfig(
                "bootstrap requires n_samples >= 2",
            ));
        }
        if y.iter().any(|v| !v.is_finite()) {
            return Err(FitError::NonFiniteInput("y"));
        }
        let eff_loss = config.effective_loss(self.loss);
        let eff_priors = config.effective_priors(&self.priors);
        eff_loss.validate()?;
        if !eff_loss.is_linear() && self.objective != Objective::LeastSquares {
            return Err(FitError::InvalidConfig(
                "non-linear robust Loss in bootstrap is only supported with Objective::LeastSquares",
            ));
        }
        self.objective.validate(y.len())?;
        if matches!(
            config.method,
            BootstrapMethod::Residual | BootstrapMethod::Wild | BootstrapMethod::ParametricNormal
        ) && matches!(
            self.objective,
            Objective::PoissonCash
                | Objective::NegativeBinomial { .. }
                | Objective::Binomial
                | Objective::PoissonGaussianBg { .. }
                | Objective::PoissonWStat { .. }
        ) {
            return Err(FitError::InvalidConfig(
                "Residual, Wild, and ParametricNormal bootstrap generate signed continuous y values and cannot be used with count or Binomial likelihoods; use Pairs or ParametricPoisson",
            ));
        }
        if config.method == BootstrapMethod::ParametricPoisson
            && matches!(self.objective, Objective::Binomial)
        {
            return Err(FitError::InvalidConfig(
                "ParametricPoisson bootstrap cannot be used with Objective::Binomial proportions",
            ));
        }
        if config.method == BootstrapMethod::Pairs && matches!(weights, Weights::Covariance(_)) {
            return Err(FitError::InvalidConfig(
                "BootstrapMethod::Pairs is incompatible with Weights::Covariance (duplicate rows create a singular covariance); use Residual, Wild, or ParametricNormal",
            ));
        }
        Self::validate_confidence(config.confidence)?;

        let m = x.len();
        let resolved_full = weights.resolve_whitening(y)?;
        let fitted = self.eval(x)?;
        let residuals: Vec<f64> = y.iter().zip(fitted.iter()).map(|(&yi, &fi)| yi - fi).collect();

        // Precompute whitened active residuals for BootstrapMethod::Residual
        let active_whitened_res: Vec<f64> = if config.method == BootstrapMethod::Residual {
            match &resolved_full {
                ResolvedWeights::Unweighted => residuals.clone(),
                ResolvedWeights::Diag(sw) => residuals
                    .iter()
                    .zip(sw.iter())
                    .filter_map(|(&r, &s)| (s > 0.0).then_some(s * r))
                    .collect(),
                ResolvedWeights::Cholesky(l) => {
                    let r_vec = nalgebra::DVector::from_column_slice(&residuals);
                    l.solve_lower_triangular(&r_vec)
                        .ok_or(FitError::SingularCovariance)?
                        .as_slice()
                        .to_vec()
                }
            }
        } else {
            Vec::new()
        };
        if config.method == BootstrapMethod::Residual && active_whitened_res.is_empty() {
            return Err(FitError::InvalidConfig(
                "BootstrapMethod::Residual requires at least one active (positive-weight) residual",
            ));
        }

        // Determine per-point noise std or GLS Cholesky factor for ParametricNormal.
        let param_normal_scale = if self.scale_covar {
            self.reduced_chisq.unwrap_or(1.0).max(0.0).sqrt()
        } else {
            1.0
        };
        let (sigma_vec, gls_cholesky): (Vec<f64>, Option<DMatrix<f64>>) =
            if config.method == BootstrapMethod::ParametricNormal {
                match &resolved_full {
                    ResolvedWeights::Unweighted => (
                        vec![self.reduced_chisq.unwrap_or(1.0).max(0.0).sqrt(); m],
                        None,
                    ),
                    ResolvedWeights::Diag(sw) => (
                        sw.iter()
                            .map(|&s| if s > 0.0 { param_normal_scale / s } else { 0.0 })
                            .collect(),
                        None,
                    ),
                    ResolvedWeights::Cholesky(l) => (Vec::new(), Some(l.clone())),
                }
            } else {
                (Vec::new(), None)
            };

        // Warm-start every replicate at the converged solution while preserving parameter bounds
        // (nudging exact boundary hits slightly interior so smooth latent solvers have non-zero gradient).
        let mut warm_params = self.params.clone();
        nudge_exact_bound_free_params(&mut warm_params);
        let warm_compiled = self.compiled.source_model.compile(&warm_params)?;
        for prior in eff_priors {
            prior.validate(warm_compiled.mapping())?;
        }
        let n_params = self.param_names.len();
        let orig_vals: Vec<f64> = self
            .param_names
            .iter()
            .map(|name| self.params.value(name.as_str()).unwrap_or(0.0))
            .collect();

        let cancelled = AtomicBool::new(false);
        let completed_reps = AtomicUsize::new(0);

        let run_one = |rep: usize| -> Option<Vec<f64>> {
            if cancelled.load(Ordering::Relaxed) {
                return None;
            }
            let mut rng = Rng::new(config.seed ^ ((rep as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
            let (xb, yb, wb, obj_b) = match config.method {
                BootstrapMethod::Pairs => {
                    let mut idx = Vec::with_capacity(m);
                    for _ in 0..m {
                        idx.push(rng.next_usize(m));
                    }
                    let xb: Vec<X> = idx.iter().map(|&i| x[i]).collect();
                    let yb: Vec<f64> = idx.iter().map(|&i| y[i]).collect();
                    let wb = subset_weights(weights, &idx).ok()?;
                    let obj_b = subset_objective(&self.objective, &idx).ok()?;
                    (xb, yb, wb, obj_b)
                }
                BootstrapMethod::Residual => {
                    let n_aw = active_whitened_res.len();
                    let mut yb = Vec::with_capacity(m);
                    match &resolved_full {
                        ResolvedWeights::Unweighted => {
                            for &fi in &fitted {
                                let r = active_whitened_res[rng.next_usize(n_aw)];
                                yb.push(fi + r);
                            }
                        }
                        ResolvedWeights::Diag(sw) => {
                            for i in 0..m {
                                if sw[i] > 0.0 {
                                    let z = active_whitened_res[rng.next_usize(n_aw)];
                                    yb.push(fitted[i] + z / sw[i]);
                                } else {
                                    yb.push(y[i]);
                                }
                            }
                        }
                        ResolvedWeights::Cholesky(l) => {
                            let z: Vec<f64> = (0..m)
                                .map(|_| active_whitened_res[rng.next_usize(n_aw)])
                                .collect();
                            for i in 0..m {
                                let mut noise = 0.0_f64;
                                for j in 0..=i {
                                    noise += l[(i, j)] * z[j];
                                }
                                yb.push(fitted[i] + noise);
                            }
                        }
                    }
                    (x.to_vec(), yb, weights.clone(), self.objective.clone())
                }
                BootstrapMethod::Wild => {
                    let mut yb = Vec::with_capacity(m);
                    for i in 0..m {
                        let sign: f64 = if (rng.next_u64() & 1) == 0 { 1.0 } else { -1.0 };
                        yb.push(sign * residuals[i] + fitted[i]);
                    }
                    (x.to_vec(), yb, weights.clone(), self.objective.clone())
                }
                BootstrapMethod::ParametricNormal => {
                    let mut yb = Vec::with_capacity(m);
                    if let Some(ref l) = gls_cholesky {
                        let z: Vec<f64> = (0..m).map(|_| rng.next_normal()).collect();
                        for i in 0..m {
                            let mut noise = 0.0_f64;
                            for j in 0..=i {
                                noise += l[(i, j)] * z[j];
                            }
                            yb.push(param_normal_scale * noise + fitted[i]);
                        }
                    } else {
                        for i in 0..m {
                            let z = rng.next_normal();
                            yb.push(sigma_vec[i] * z + fitted[i]);
                        }
                    }
                    (x.to_vec(), yb, weights.clone(), self.objective.clone())
                }
                BootstrapMethod::ParametricPoisson => {
                    let mut yb = Vec::with_capacity(m);
                    let obj_b = if let Objective::PoissonWStat {
                        bg_counts,
                        exposure_ratio,
                    } = &self.objective
                    {
                        let alpha = *exposure_ratio;
                        let mut bg_b = Vec::with_capacity(m);
                        for i in 0..m {
                            let (mu_s, b_hat) = crate::solvers::common::wstat_bin_profile(
                                fitted[i].max(0.0),
                                y[i],
                                bg_counts[i],
                                alpha,
                            )
                            .map_or_else(
                                |_| {
                                    let b = bg_counts[i].max(0.0);
                                    (alpha * b + fitted[i].max(0.0), b)
                                },
                                |(_, ms, bh)| (ms.max(0.0), bh.max(0.0)),
                            );
                            yb.push(rng.next_poisson(mu_s) as f64);
                            bg_b.push(rng.next_poisson(b_hat) as f64);
                        }
                        Objective::PoissonWStat {
                            bg_counts: bg_b,
                            exposure_ratio: alpha,
                        }
                    } else {
                        for &fi in &fitted {
                            yb.push(rng.next_poisson(fi.max(0.0)) as f64);
                        }
                        self.objective.clone()
                    };
                    (x.to_vec(), yb, weights.clone(), obj_b)
                }
            };

            let resolved = wb.resolve_whitening(&yb).ok()?;
            let (sw, cov_l) = match &resolved {
                ResolvedWeights::Unweighted => (None, None),
                ResolvedWeights::Diag(v) => (Some(v.as_slice()), None),
                ResolvedWeights::Cholesky(l) => (None, Some(l)),
            };
            let problem = FitProblem {
                x: &xb,
                y: &yb,
                sqrt_weights: sw,
                cov_cholesky: cov_l,
                loss: eff_loss,
                objective: obj_b,
                priors: eff_priors,
                scale_covar: self.scale_covar,
                callback: None,
                record_history: false,
            };
            let mut scratch = EvalScratch::new(&warm_compiled, xb.len());
            let rep_fit = solver.solve(&warm_compiled, &problem, &mut scratch);
            let done = completed_reps.fetch_add(1, Ordering::Relaxed) + 1;
            if let Some(ref cb) = config.callback
                && cb(done) == CallbackAction::Stop
            {
                cancelled.store(true, Ordering::Relaxed);
            }
            let rep_fit = rep_fit.ok()?;
            if !rep_fit.converged() {
                return None;
            }

            let mut draw = Vec::with_capacity(n_params);
            for name in &self.param_names {
                let v = rep_fit.value(name.as_str()).ok()?;
                if !v.is_finite() {
                    return None;
                }
                draw.push(v);
            }
            Some(draw)
        };

        #[cfg(feature = "parallel")]
        let draws: Vec<Vec<f64>> = (0..config.n_samples)
            .into_par_iter()
            .filter_map(run_one)
            .collect();
        #[cfg(not(feature = "parallel"))]
        let draws: Vec<Vec<f64>> = (0..config.n_samples).filter_map(run_one).collect();

        let stopped_early = cancelled.load(Ordering::Relaxed);
        let n_attempted = if stopped_early {
            completed_reps.load(Ordering::Relaxed).max(draws.len())
        } else {
            config.n_samples
        };
        let n_converged = draws.len();
        if n_converged < 2 {
            return Err(FitError::InvalidConfig(
                if stopped_early {
                    "bootstrap stopped early by callback before 2 replicates converged"
                } else {
                    "fewer than 2 bootstrap replicates converged"
                },
            ));
        }

        let norm = Normal::new(0.0, 1.0)
            .map_err(|_| FitError::InvalidConfig("failed to construct standard normal"))?;
        let alpha = 1.0 - config.confidence;
        let q_lo = 0.5 * alpha;
        let q_hi = 0.5f64 * -alpha + 1.0;
        let z_lo = norm.inverse_cdf(q_lo);
        let z_hi = norm.inverse_cdf(q_hi);

        // Infinitesimal-jackknife BCa acceleration a_j = sum(L_ij^3) / (6 * (sum(L_ij^2))^(3/2))
        let accel = self.compute_bca_acceleration(x, y, &resolved_full, &fitted, &residuals, eff_loss);

        let mut means = vec![0.0_f64; n_params];
        let mut summaries = BTreeMap::new();
        for j in 0..n_params {
            let mut col: Vec<f64> = draws.iter().map(|d| d[j]).collect();
            let mean = col.iter().sum::<f64>() / (n_converged as f64);
            means[j] = mean;
            let var = col
                .iter()
                .map(|&v| (v - mean) * (v - mean))
                .sum::<f64>()
                / ((n_converged - 1) as f64);
            let std = var.max(0.0).sqrt();

            // Bias-corrected and accelerated (BCa) quantile endpoints.
            let n_less = col.iter().filter(|&&v| v < orig_vals[j]).count();
            let frac = ((n_less as f64) / (n_converged as f64)).clamp(
                0.5 / (n_converged as f64),
                1.0 - 0.5 / (n_converged as f64),
            );
            let z0 = norm.inverse_cdf(frac);
            let a_j = accel[j];
            let bca_q = |z_a: f64| -> f64 {
                if !z_a.is_finite() {
                    return if z_a.is_sign_positive() { 1.0 } else { 0.0 };
                }
                let num = z0 + z_a;
                let den = a_j * -num + 1.0;
                if den <= 1e-12 {
                    return if num >= 0.0 { 1.0 } else { 0.0 };
                }
                let arg = z0 + num / den;
                if arg.is_finite() {
                    norm.cdf(arg).clamp(0.0, 1.0)
                } else if arg.is_sign_positive() {
                    1.0
                } else {
                    0.0
                }
            };
            let bc_lo_q = bca_q(z_lo);
            let bc_hi_q = bca_q(z_hi);

            col.sort_by(f64::total_cmp);
            summaries.insert(
                self.param_names[j].clone(),
                BootstrapParamSummary {
                    mean,
                    std,
                    median: sorted_quantile(&col, 0.5),
                    ci_lower: sorted_quantile(&col, q_lo),
                    ci_upper: sorted_quantile(&col, q_hi),
                    bias_corrected_ci_lower: sorted_quantile(&col, bc_lo_q),
                    bias_corrected_ci_upper: sorted_quantile(&col, bc_hi_q),
                },
            );
        }

        let mut covariance = DMatrix::<f64>::zeros(n_params, n_params);
        let denom = (n_converged - 1) as f64;
        for a in 0..n_params {
            for b in a..n_params {
                let mut acc = 0.0_f64;
                for d in &draws {
                    acc += (d[a] - means[a]) * (d[b] - means[b]);
                }
                let c = acc / denom;
                covariance[(a, b)] = c;
                covariance[(b, a)] = c;
            }
        }

        Ok(BootstrapResult {
            param_names: self.param_names.clone(),
            samples: draws,
            summaries,
            covariance,
            n_attempted,
            n_converged,
            convergence_rate: (n_converged as f64) / (n_attempted.max(1) as f64),
            stopped_early,
        })
    }

    fn compute_bca_acceleration(
        &self,
        x: &[X],
        y: &[f64],
        resolved: &ResolvedWeights,
        fitted: &[f64],
        residuals: &[f64],
        eff_loss: Loss,
    ) -> Vec<f64> {
        let m = x.len();
        let p = self.compiled.n_free();
        let n_total = self.param_names.len();
        let mut accel = vec![0.0_f64; n_total];
        if m < 3 || p == 0 {
            return accel;
        }
        let mut scratch = EvalScratch::new(&self.compiled, m);
        if self
            .compiled
            .eval_and_jacobian(&mut scratch, x, &self.phi)
            .is_err()
        {
            return accel;
        }
        let jac_phi = &scratch.reg_jacs[..m * p];
        let mut m_mat = DMatrix::<f64>::zeros(n_total, p);
        for c in 0..p {
            for r in 0..n_total {
                m_mat[(r, c)] = scratch.m_jac[c * n_total + r];
            }
        }
        let m_cov = &m_mat * &self.cov_phi; // n_total x p

        // Compute per-observation / per-whitened-datum score vector psi_i (length p)
        // so GLS Cholesky, robust M-estimator losses, and GLM likelihoods produce exact
        // empirical influence values L_i = M * cov_phi * psi_i.
        let mut s2 = vec![0.0_f64; n_total];
        let mut s3 = vec![0.0_f64; n_total];
        let mut j_row = nalgebra::DVector::<f64>::zeros(p);

        if let ResolvedWeights::Cholesky(l) = resolved {
            let r_vec = nalgebra::DVector::from_column_slice(residuals);
            let j_mat = DMatrix::from_column_slice(m, p, jac_phi);
            let (Some(z), Some(jw)) = (
                l.solve_lower_triangular(&r_vec),
                l.solve_lower_triangular(&j_mat),
            ) else {
                return accel;
            };
            for i in 0..m {
                let zi = z[i];
                let score_w = match &self.objective {
                    Objective::StudentT { nu } => ((nu + 1.0) / (nu + zi * zi)) * zi,
                    _ => {
                        if eff_loss.is_linear() {
                            zi
                        } else {
                            eff_loss.eval_rho_and_deriv(zi * zi).1 * zi
                        }
                    }
                };
                for c in 0..p {
                    j_row[c] = jw[(i, c)];
                }
                let infl = &m_cov * (&j_row * score_w);
                for j in 0..n_total {
                    let v = infl[j];
                    let v2 = v * v;
                    s2[j] += v2;
                    s3[j] += v2 * v;
                }
            }
        } else {
            let sw_opt = match resolved {
                ResolvedWeights::Diag(sw) => Some(sw.as_slice()),
                _ => None,
            };
            for i in 0..m {
                let swi = sw_opt.map_or(1.0, |s| s[i]);
                if sw_opt.is_some() && swi <= 0.0 {
                    continue;
                }
                let fi = fitted[i];
                let ri = residuals[i];
                let score_mult = match &self.objective {
                    Objective::LeastSquares => {
                        let rw = swi * ri;
                        let rho_p = if eff_loss.is_linear() {
                            1.0
                        } else {
                            eff_loss.eval_rho_and_deriv(rw * rw).1
                        };
                        swi * swi * rho_p * ri
                    }
                    Objective::StudentT { nu } => {
                        let rw = swi * ri;
                        swi * swi * ((nu + 1.0) / (nu + rw * rw)) * ri
                    }
                    Objective::PoissonCash => ri / fi.max(POISSON_MODEL_FLOOR),
                    Objective::NegativeBinomial { alpha } => {
                        let f_pos = fi.max(POISSON_MODEL_FLOOR);
                        ri / (f_pos * (alpha * f_pos + 1.0))
                    }
                    Objective::Binomial => {
                        let ni = swi * swi;
                        let f_c = fi.clamp(1e-12, 1.0 - 1e-12);
                        ni * ri / (f_c * (1.0 - f_c))
                    }
                    Objective::PoissonGaussianBg { bg, bg_sigma } => {
                        let sig2 = bg_sigma[i] * bg_sigma[i];
                        let d = bg[i] - sig2 - fi;
                        let disc = (d * d + 4.0 * (sig2 * y[i] + fi * (bg[i] - sig2)))
                            .max(0.0);
                        let b_hat = (0.5 * (d + disc.sqrt())).max(0.0);
                        let mu = (fi + b_hat).max(POISSON_MODEL_FLOOR);
                        (y[i] - mu) / mu
                    }
                    Objective::PoissonWStat {
                        bg_counts,
                        exposure_ratio,
                    } => crate::solvers::common::wstat_bin_profile(
                        fi.max(0.0),
                        y[i],
                        bg_counts[i],
                        *exposure_ratio,
                    )
                    .map_or(0.0, |(_, mu_s, _)| {
                        if y[i] > 0.0 {
                            (y[i] - mu_s) / mu_s.max(POISSON_MODEL_FLOOR)
                        } else {
                            -1.0
                        }
                    }),
                    Objective::CensoredNormal { upper_limit } => {
                        let rw = swi * ri;
                        if upper_limit[i] {
                            let (_, mills) = crate::solvers::common::neg_log_phi_and_mills(rw);
                            -swi * mills
                        } else {
                            swi * rw
                        }
                    }
                };
                for c in 0..p {
                    j_row[c] = jac_phi[c * m + i];
                }
                let infl = &m_cov * (&j_row * score_mult);
                for j in 0..n_total {
                    let v = infl[j];
                    let v2 = v * v;
                    s2[j] += v2;
                    s3[j] += v2 * v;
                }
            }
        }
        for j in 0..n_total {
            if s2[j] > 1e-30 {
                let a = s3[j] / (6.0 * s2[j].powf(1.5));
                if a.is_finite() {
                    accel[j] = a.clamp(-0.25, 0.25);
                }
            }
        }
        accel
    }
}

/// Linearly interpolated quantile on a non-empty sorted slice.
pub(crate) fn sorted_quantile(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return f64::NAN;
    }
    if n == 1 {
        return sorted[0];
    }
    let pos = q.clamp(0.0, 1.0) * ((n - 1) as f64);
    let lo = (pos.floor() as usize).min(n - 1);
    let hi = (pos.ceil() as usize).min(n - 1);
    let frac = pos - (lo as f64);
    let diff = sorted[hi] - sorted[lo];
    if diff.is_finite() {
        frac * diff + sorted[lo]
    } else {
        (1.0 - frac) * sorted[lo] + frac * sorted[hi]
    }
}

/// Lightweight deterministic SplitMix64 PRNG with Normal and Poisson samplers.
struct Rng {
    state: u64,
    spare_normal: Option<f64>,
}

impl Rng {
    const fn new(seed: u64) -> Self {
        Self {
            state: seed,
            spare_normal: None,
        }
    }

    const fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        // Uniform in (0, 1) excluding 0.0 to keep ln() safe.
        let u = ((self.next_u64() >> 11) as f64 + 0.5) * (1.0 / ((1_u64 << 53) as f64));
        u.clamp(1e-16, 1.0 - 1e-16)
    }

    const fn next_usize(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper
    }

    fn next_normal(&mut self) -> f64 {
        if let Some(z) = self.spare_normal.take() {
            return z;
        }
        let u1 = self.next_f64();
        let u2 = self.next_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = TAU * u2;
        self.spare_normal = Some(r * theta.sin());
        r * theta.cos()
    }

    fn next_poisson(&mut self, lambda: f64) -> u64 {
        if lambda <= 0.0 {
            return 0;
        }
        if lambda < 30.0 {
            // Exact Knuth algorithm.
            let l = (-lambda).exp();
            let mut k = 0_u64;
            let mut p = 1.0_f64;
            loop {
                k += 1;
                p *= self.next_f64();
                if p <= l {
                    return k - 1;
                }
            }
        } else {
            // Normal approximation with continuity correction for large lambda.
            let z = self.next_normal();
            let v = (lambda.sqrt() * z + lambda).round();
            if v <= 0.0 { 0 } else { v as u64 }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::Linear;
    use crate::{Model, TrustRegionLm};

    #[test]
    fn bca_confidence_near_one_never_produces_nan() {
        let lin = Linear::new("l_");
        let model = Model::leaf(lin);
        let params = model.make_params().unwrap();
        let x = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        let y = [1.0, 3.1, 4.9, 7.2, 8.8, 11.1];
        let rep = model
            .fit(&params, &x, &y)
            .weights(Weights::Unweighted)
            .solver(TrustRegionLm::default())
            .run()
            .unwrap();
        let cfg = BootstrapConfig::default()
            .with_n_samples(12)
            .with_confidence(1.0 - 1e-16)
            .with_seed(7);
        let boot = rep
            .bootstrap(&x, &y, &Weights::Unweighted, &TrustRegionLm::default(), &cfg)
            .unwrap();
        for s in boot.summaries.values() {
            assert!(
                s.bias_corrected_ci_lower.is_finite()
                    && s.bias_corrected_ci_upper.is_finite()
                    && s.bias_corrected_ci_lower <= s.bias_corrected_ci_upper,
                "invalid BCa bounds: {s:?}"
            );
        }
    }
}
