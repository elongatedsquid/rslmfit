//! Nonparametric and parametric bootstrap uncertainty estimation for [`FitReport`].
//!
//! Supports pairs (case) resampling, residual resampling, parametric Gaussian
//! resampling, and parametric Poisson resampling, parallelized via `rayon` when
//! the `parallel` feature is enabled.

use std::collections::BTreeMap;
use std::f64::consts::TAU;

use nalgebra::DMatrix;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};
use statrs::distribution::{ContinuousCDF, Normal};

use crate::error::{FitError, Result};
use crate::model_selection::subset_weights;
use crate::objective::{Loss, ResolvedWeights, Weights};
use crate::params::ParamKey;
use crate::prior::Prior;
use crate::report::FitReport;
use crate::solver::{FitProblem, Solver};
use crate::tape::EvalScratch;

/// Bootstrap resampling strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum BootstrapMethod {
    /// Resample `(x_i, y_i, w_i)` pairs with replacement (robust to heteroscedasticity).
    Pairs,
    /// Resample fitted residuals with replacement and add to $\hat{y}_i$.
    Residual,
    /// Draw synthetic Gaussian observations $y_i^* \sim \mathcal{N}(\hat{y}_i, \sigma_i^2)$.
    ParametricNormal,
    /// Draw synthetic Poisson counts $y_i^* \sim \text{Poisson}(\hat{y}_i)$.
    ParametricPoisson,
}

/// Configuration for [`FitReport::bootstrap`].
#[derive(Debug, Clone)]
pub struct BootstrapConfig {
    /// Number of bootstrap replicates (default: `200`).
    pub n_samples: usize,
    /// Resampling method (default: [`BootstrapMethod::Pairs`]).
    pub method: BootstrapMethod,
    /// Deterministic PRNG seed (default: `0x5EED_B007`).
    pub seed: u64,
    /// Nominal confidence interval coverage in `(0, 1)` (default: `0.95`).
    pub confidence: f64,
    /// Robust loss passed to each bootstrap refit (default: [`Loss::Linear`]).
    pub loss: Loss,
    /// Optional MAP priors passed to each bootstrap refit.
    pub priors: Vec<Prior>,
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
        }
    }
}

impl BootstrapConfig {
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
        self
    }

    /// Attach MAP priors to each refit.
    #[must_use]
    pub fn with_priors(mut self, priors: Vec<Prior>) -> Self {
        self.priors = priors;
        self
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
        Self::validate_confidence(config.confidence)?;

        let m = x.len();
        let resolved_full = weights.resolve_whitening(y)?;
        let fitted = self.eval(x)?;
        let residuals: Vec<f64> = y.iter().zip(fitted.iter()).map(|(&yi, &fi)| yi - fi).collect();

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
        // (essential when the original report came from physical-space solvers like Trf or LbfgsB).
        let warm_compiled = self.compiled.source_model.compile(&self.params)?;
        let n_params = self.param_names.len();
        let orig_vals: Vec<f64> = self
            .param_names
            .iter()
            .map(|name| self.params.value(name.as_str()).unwrap_or(0.0))
            .collect();

        let run_one = |rep: usize| -> Option<Vec<f64>> {
            let mut rng = Rng::new(config.seed ^ ((rep as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
            let (xb, yb, wb) = match config.method {
                BootstrapMethod::Pairs => {
                    let mut idx = Vec::with_capacity(m);
                    for _ in 0..m {
                        idx.push(rng.next_usize(m));
                    }
                    let xb: Vec<X> = idx.iter().map(|&i| x[i]).collect();
                    let yb: Vec<f64> = idx.iter().map(|&i| y[i]).collect();
                    let wb = subset_weights(weights, &idx).ok()?;
                    (xb, yb, wb)
                }
                BootstrapMethod::Residual => {
                    let mut yb = Vec::with_capacity(m);
                    for &fi in &fitted {
                        let r = residuals[rng.next_usize(m)];
                        yb.push(fi + r);
                    }
                    (x.to_vec(), yb, weights.clone())
                }
                BootstrapMethod::ParametricNormal => {
                    let mut yb = Vec::with_capacity(m);
                    if let Some(ref l) = gls_cholesky {
                        let z: Vec<f64> = (0..m).map(|_| rng.next_normal()).collect();
                        for i in 0..m {
                            let mut noise = 0.0_f64;
                            for j in 0..=i {
                                noise = l[(i, j)].mul_add(z[j], noise);
                            }
                            yb.push(param_normal_scale.mul_add(noise, fitted[i]));
                        }
                    } else {
                        for i in 0..m {
                            let z = rng.next_normal();
                            yb.push(sigma_vec[i].mul_add(z, fitted[i]));
                        }
                    }
                    (x.to_vec(), yb, weights.clone())
                }
                BootstrapMethod::ParametricPoisson => {
                    let mut yb = Vec::with_capacity(m);
                    for &fi in &fitted {
                        yb.push(rng.next_poisson(fi.max(0.0)) as f64);
                    }
                    (x.to_vec(), yb, weights.clone())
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
                loss: config.loss,
                objective: self.objective.clone(),
                priors: &config.priors,
                scale_covar: self.scale_covar,
            };
            let mut scratch = EvalScratch::new(&warm_compiled, xb.len());
            let rep_fit = solver.solve(&warm_compiled, &problem, &mut scratch).ok()?;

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

        let n_converged = draws.len();
        if n_converged < 2 {
            return Err(FitError::InvalidConfig(
                "fewer than 2 bootstrap replicates converged",
            ));
        }

        let norm = Normal::new(0.0, 1.0)
            .map_err(|_| FitError::InvalidConfig("failed to construct standard normal"))?;
        let alpha = 1.0 - config.confidence;
        let q_lo = 0.5 * alpha;
        let q_hi = 0.5f64.mul_add(-alpha, 1.0);
        let z_alpha = norm.inverse_cdf(q_hi);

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

            // Bias-correction z0 = Phi^-1(P(theta* < theta_hat)).
            let n_less = col.iter().filter(|&&v| v < orig_vals[j]).count();
            let frac = ((n_less as f64) / (n_converged as f64)).clamp(
                0.5 / (n_converged as f64),
                1.0 - 0.5 / (n_converged as f64),
            );
            let z0 = norm.inverse_cdf(frac);
            let bc_lo_q = norm.cdf(2.0f64.mul_add(z0, -z_alpha)).clamp(0.0, 1.0);
            let bc_hi_q = norm.cdf(2.0f64.mul_add(z0, z_alpha)).clamp(0.0, 1.0);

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
                    acc = (d[a] - means[a]).mul_add(d[b] - means[b], acc);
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
            n_attempted: config.n_samples,
            n_converged,
            convergence_rate: (n_converged as f64) / (config.n_samples as f64),
        })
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
    frac.mul_add(sorted[hi] - sorted[lo], sorted[lo])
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
            let v = lambda.sqrt().mul_add(z, lambda).round();
            if v <= 0.0 { 0 } else { v as u64 }
        }
    }
}
