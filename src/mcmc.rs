//! Affine-invariant Goodman–Weare (2010) stretch-move MCMC ensemble sampler
//! operating directly on [`crate::CompiledModel`] + [`Objective`] + [`Weights`] + [`Prior`]s.

use std::collections::BTreeMap;
use std::f64::consts::TAU;
use std::fmt;
use std::sync::Arc;

use nalgebra::DMatrix;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::bootstrap::sorted_quantile;
use crate::error::{FitError, Result};
use crate::objective::{Loss, Objective, ResolvedWeights, Weights};
use crate::params::{ParamKey, Tie};
use crate::prior::{Prior, eval_priors_cost};
use crate::report::FitReport;
use crate::solver::{CallbackAction, ProgressCallback};
use crate::solvers::common::eval_scalar_cost_gls;
use crate::tape::EvalScratch;

/// Configuration for [`EnsembleSampler`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct McmcConfig {
    /// Number of ensemble walkers (must be even and $\ge 2 p_{\text{free}}$).
    /// Setting `0` chooses `max(2 * n_free + 2, 16)` automatically.
    pub n_walkers: usize,
    /// Total number of MCMC steps per walker (including `burn_in`).
    pub n_steps: usize,
    /// Number of initial steps discarded as burn-in (`burn_in < n_steps`).
    pub burn_in: usize,
    /// Thinning interval for retained samples (`>= 1`).
    pub thin: usize,
    /// Goodman–Weare stretch scale parameter $a > 1$ (default: `2.0`).
    pub stretch_a: f64,
    /// Initial walker ball radius in units of latent-space standard deviations (default: `1e-1`).
    pub init_scale: f64,
    /// Deterministic PRNG seed (default: `0xA1F1_4E10`).
    pub seed: u64,
    /// When `true` and the objective is linear [`Objective::LeastSquares`], analytically
    /// marginalize over unknown observation variance $\sigma^2$ with Jeffreys prior
    /// $p(\sigma^2) \propto 1/\sigma^2$, yielding the exact Student-$t$ marginal
    /// log-likelihood $-\frac{N}{2}\ln(\text{RSS}(\theta))$ instead of plugging in fixed
    /// $\hat{\sigma}^2 = \chi^2_\nu$ (default: `false`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub marginalize_sigma: bool,
}

impl Default for McmcConfig {
    fn default() -> Self {
        Self {
            n_walkers: 0,
            n_steps: 1500,
            burn_in: 400,
            thin: 1,
            stretch_a: 2.0,
            init_scale: 0.1,
            seed: 0xA1F1_4E10,
            marginalize_sigma: false,
        }
    }
}

impl McmcConfig {
    /// Set the number of walkers (`0` for automatic).
    #[must_use]
    pub const fn with_n_walkers(mut self, n_walkers: usize) -> Self {
        self.n_walkers = n_walkers;
        self
    }

    /// Set the total number of steps per walker.
    #[must_use]
    pub const fn with_n_steps(mut self, n_steps: usize) -> Self {
        self.n_steps = n_steps;
        self
    }

    /// Set the number of burn-in steps discarded from each walker.
    #[must_use]
    pub const fn with_burn_in(mut self, burn_in: usize) -> Self {
        self.burn_in = burn_in;
        self
    }

    /// Set the thinning interval (`>= 1`).
    #[must_use]
    pub const fn with_thin(mut self, thin: usize) -> Self {
        self.thin = thin;
        self
    }

    /// Set the Goodman–Weare stretch parameter $a > 1$.
    #[must_use]
    pub const fn with_stretch_a(mut self, stretch_a: f64) -> Self {
        self.stretch_a = stretch_a;
        self
    }

    /// Set the initial walker ball scale around the MAP/MLE estimate.
    #[must_use]
    pub const fn with_init_scale(mut self, init_scale: f64) -> Self {
        self.init_scale = init_scale;
        self
    }

    /// Set the PRNG seed.
    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Enable or disable analytical marginalization over unknown $\sigma^2$
    /// (Jeffreys prior Student-$t$ marginal posterior for linear `LeastSquares`).
    #[must_use]
    pub const fn with_marginalize_sigma(mut self, marginalize_sigma: bool) -> Self {
        self.marginalize_sigma = marginalize_sigma;
        self
    }
}

/// Posterior summary and convergence diagnostics for a single parameter.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct McmcParamSummary {
    /// Posterior median (50th percentile).
    pub median: f64,
    /// Posterior mean.
    pub mean: f64,
    /// Posterior standard deviation.
    pub std: f64,
    /// 16th percentile (lower $1\sigma$-equivalent credible bound).
    pub q16: f64,
    /// 84th percentile (upper $1\sigma$-equivalent credible bound).
    pub q84: f64,
    /// 2.5th percentile (lower 95% credible bound).
    pub q025: f64,
    /// 97.5th percentile (upper 95% credible bound).
    pub q975: f64,
    /// Split-chain Gelman–Rubin potential scale reduction factor $\hat{R}$ ($\approx 1.0$ at convergence).
    pub r_hat: f64,
    /// Estimated effective sample size (ESS) across all walkers.
    pub ess: f64,
}

/// Posterior chain produced by [`EnsembleSampler::sample`].
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct McmcChain {
    /// Ordered parameter names matching columns of `samples`.
    pub param_names: Vec<String>,
    /// Flattened post-burn-in thinned physical parameter draws (`n_draws` × `n_params`).
    pub samples: Vec<Vec<f64>>,
    /// Log-posterior density at each retained draw.
    pub log_prob: Vec<f64>,
    /// Mean Metropolis–Hastings acceptance fraction across all post-init proposals.
    pub acceptance_fraction: f64,
    /// Number of walkers used.
    pub n_walkers: usize,
    /// Total steps executed per walker.
    pub n_steps: usize,
    /// Burn-in steps discarded per walker.
    pub burn_in: usize,
    /// Thinning factor applied.
    pub thin: usize,
    /// Per-parameter posterior summaries and convergence diagnostics.
    pub summaries: BTreeMap<String, McmcParamSummary>,
    /// `true` if a user-supplied progress callback stopped sampling early.
    #[cfg_attr(feature = "serde", serde(default))]
    pub stopped_early: bool,
}

impl McmcChain {
    /// Look up the posterior summary for parameter `key`.
    pub fn summary(&self, key: impl ParamKey) -> Result<McmcParamSummary> {
        let name = key.as_param_name();
        self.summaries
            .get(name)
            .copied()
            .ok_or_else(|| FitError::UnknownParameter(name.to_owned()))
    }

    /// Compute an arbitrary posterior quantile $q \in [0, 1]$ for parameter `key`.
    pub fn quantile(&self, key: impl ParamKey, q: f64) -> Result<f64> {
        if !q.is_finite() || !(0.0..=1.0).contains(&q) {
            return Err(FitError::InvalidConfig(
                "quantile must be finite and in [0, 1]",
            ));
        }
        let name = key.as_param_name();
        let col_idx = self
            .param_names
            .iter()
            .position(|n| n == name)
            .ok_or_else(|| FitError::UnknownParameter(name.to_owned()))?;
        if self.samples.is_empty() {
            return Err(FitError::InvalidConfig("McmcChain has no retained samples"));
        }
        let mut col = Vec::with_capacity(self.samples.len());
        for s in &self.samples {
            let Some(&v) = s.get(col_idx) else {
                return Err(FitError::LengthMismatch {
                    field: "McmcChain::samples",
                    expected: self.param_names.len(),
                    got: s.len(),
                });
            };
            if !v.is_finite() {
                return Err(FitError::NonFiniteInput("McmcChain::samples"));
            }
            col.push(v);
        }
        col.sort_by(f64::total_cmp);
        let out = sorted_quantile(&col, q);
        if !out.is_finite() {
            return Err(FitError::NonFiniteEvaluation);
        }
        Ok(out)
    }

    /// Evaluate an arbitrary derived expression (`Tie`) across all retained posterior
    /// samples and return its exact posterior summary (median, mean, std, credible
    /// intervals, split-$\hat{R}$, and ESS).
    pub fn eval_derived(&self, expr: &Tie) -> Result<McmcParamSummary> {
        let n_cols = self.param_names.len();
        let idx_of = |name: &str| -> Result<usize> {
            self.param_names
                .iter()
                .position(|n| n == name)
                .ok_or_else(|| FitError::UnknownParameter(name.to_owned()))
        };
        let get_col = |row: &[f64], idx: usize| -> Result<f64> {
            row.get(idx).copied().ok_or(FitError::LengthMismatch {
                field: "McmcChain::samples",
                expected: n_cols,
                got: row.len(),
            })
        };
        let push_checked = |vals: &mut Vec<f64>, v: f64| -> Result<()> {
            if !v.is_finite() {
                return Err(FitError::NonFiniteEvaluation);
            }
            vals.push(v);
            Ok(())
        };
        let mut vals = Vec::with_capacity(self.samples.len());
        match expr {
            Tie::Alias(target) => {
                let idx = idx_of(target)?;
                for s in &self.samples {
                    push_checked(&mut vals, get_col(s, idx)?)?;
                }
            }
            Tie::Scale { target, factor } => {
                let idx = idx_of(target)?;
                for s in &self.samples {
                    push_checked(&mut vals, factor * get_col(s, idx)?)?;
                }
            }
            Tie::Affine {
                target,
                scale,
                offset,
            } => {
                let idx = idx_of(target)?;
                for s in &self.samples {
                    push_checked(&mut vals, scale * get_col(s, idx)? + *offset)?;
                }
            }
            Tie::LinearComb { terms, offset } => {
                let mut pairs = Vec::with_capacity(terms.len());
                for (name, coeff) in terms {
                    pairs.push((idx_of(name)?, *coeff));
                }
                for s in &self.samples {
                    let mut v = *offset;
                    for &(idx, c) in &pairs {
                        v += c * get_col(s, idx)?;
                    }
                    push_checked(&mut vals, v)?;
                }
            }
            Tie::Expr(nl) => {
                let mut indices = Vec::with_capacity(nl.inputs.len());
                for name in &nl.inputs {
                    indices.push(idx_of(name)?);
                }
                let mut buf = vec![0.0_f64; indices.len()];
                for s in &self.samples {
                    for (slot, &idx) in indices.iter().enumerate() {
                        buf[slot] = get_col(s, idx)?;
                    }
                    push_checked(&mut vals, nl.kernel.eval_f64(&buf))?;
                }
            }
        }

        if vals.is_empty() {
            return Err(FitError::InvalidConfig("McmcChain has no retained samples"));
        }
        let n = vals.len();
        let mean = vals.iter().sum::<f64>() / (n as f64);
        let var = if n > 1 {
            vals.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / ((n - 1) as f64)
        } else {
            0.0
        };
        let std = var.max(0.0).sqrt();

        // Reconstruct per-walker traces (samples are stored walker-major)
        let per_walker = if self.n_walkers > 0 && n.is_multiple_of(self.n_walkers) {
            n / self.n_walkers
        } else {
            0
        };
        let (r_hat, ess) = if per_walker >= 4 {
            let chains: Vec<Vec<f64>> = (0..self.n_walkers)
                .map(|w| vals[w * per_walker..(w + 1) * per_walker].to_vec())
                .collect();
            split_rhat_and_ess(&chains)
        } else {
            (1.0, n as f64)
        };

        vals.sort_by(f64::total_cmp);
        let summary = McmcParamSummary {
            median: sorted_quantile(&vals, 0.5),
            mean,
            std,
            q16: sorted_quantile(&vals, 0.16),
            q84: sorted_quantile(&vals, 0.84),
            q025: sorted_quantile(&vals, 0.025),
            q975: sorted_quantile(&vals, 0.975),
            r_hat,
            ess,
        };
        if !summary.median.is_finite()
            || !summary.mean.is_finite()
            || !summary.std.is_finite()
            || !summary.q16.is_finite()
            || !summary.q84.is_finite()
            || !summary.q025.is_finite()
            || !summary.q975.is_finite()
            || !summary.ess.is_finite()
            || summary.r_hat.is_nan()
        {
            return Err(FitError::NonFiniteEvaluation);
        }
        Ok(summary)
    }

    /// Empirical posterior covariance matrix across all retained draws.
    pub fn covariance(&self) -> DMatrix<f64> {
        let n_params = self.param_names.len();
        let n_draws = self.samples.len();
        let mut cov = DMatrix::<f64>::zeros(n_params, n_params);
        if n_draws < 2 || self.samples.iter().any(|s| s.len() < n_params) {
            return cov;
        }
        let nf = n_draws as f64;
        let mut means = vec![0.0_f64; n_params];
        for s in &self.samples {
            for j in 0..n_params {
                means[j] += s[j];
            }
        }
        for m in &mut means {
            *m /= nf;
        }
        let denom = (n_draws - 1) as f64;
        for a in 0..n_params {
            for b in a..n_params {
                let mut acc = 0.0_f64;
                for s in &self.samples {
                    acc += (s[a] - means[a]) * (s[b] - means[b]);
                }
                let c = acc / denom;
                cov[(a, b)] = c;
                cov[(b, a)] = c;
            }
        }
        cov
    }
}

/// Goodman–Weare (2010) affine-invariant stretch-move MCMC ensemble sampler.
///
/// Samples the exact physical-space posterior by applying the smooth bound-bijection
/// log-Jacobian correction $\sum_k \ln |d\theta_k / d\phi_k|$ in latent space,
/// eliminating hard-wall rejections while honoring all box bounds and nonlinear ties.
#[derive(Clone, Default)]
pub struct EnsembleSampler {
    /// Sampler configuration.
    pub config: McmcConfig,
    /// Optional progress / early-cancellation callback invoked after each ensemble step (`1..=n_steps`).
    pub callback: Option<ProgressCallback>,
}

impl fmt::Debug for EnsembleSampler {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EnsembleSampler")
            .field("config", &self.config)
            .field("has_callback", &self.callback.is_some())
            .finish()
    }
}

impl EnsembleSampler {
    /// Create a new [`EnsembleSampler`] with the given [`McmcConfig`].
    #[must_use]
    pub const fn new(config: McmcConfig) -> Self {
        Self {
            config,
            callback: None,
        }
    }

    /// Attach a progress / early-cancellation callback invoked after each ensemble step (`1..=n_steps`).
    #[must_use]
    pub fn with_callback<F>(mut self, callback: F) -> Self
    where
        F: Fn(usize) -> CallbackAction + Send + Sync + 'static,
    {
        self.callback = Some(Arc::new(callback));
        self
    }

    /// Run the affine-invariant ensemble sampler around `report`, automatically inheriting
    /// `report.loss()` and `report.priors()`.
    pub fn sample_report<X: Copy + Send + Sync + 'static>(
        &self,
        report: &FitReport<X>,
        x: &[X],
        y: &[f64],
        weights: &Weights,
    ) -> Result<McmcChain> {
        self.sample(report, x, y, weights, report.loss(), report.priors())
    }

    /// Run the affine-invariant ensemble sampler initialized in a small Gaussian ball
    /// around the converged [`FitReport`].
    ///
    /// Red-black half-ensemble updates are parallelized across walkers via `rayon`
    /// when the `parallel` feature is enabled.
    pub fn sample<X: Copy + Send + Sync + 'static>(
        &self,
        report: &FitReport<X>,
        x: &[X],
        y: &[f64],
        weights: &Weights,
        loss: Loss,
        priors: &[Prior],
    ) -> Result<McmcChain> {
        if x.len() != y.len() {
            return Err(FitError::LengthMismatch {
                field: "y",
                expected: x.len(),
                got: y.len(),
            });
        }
        let cfg = self.config;
        if cfg.n_steps == 0 || cfg.burn_in >= cfg.n_steps {
            return Err(FitError::InvalidConfig(
                "McmcConfig requires n_steps > 0 and burn_in < n_steps",
            ));
        }
        if cfg.thin == 0 {
            return Err(FitError::InvalidConfig("McmcConfig requires thin >= 1"));
        }
        if !cfg.stretch_a.is_finite() || cfg.stretch_a <= 1.0 {
            return Err(FitError::InvalidConfig(
                "McmcConfig requires finite stretch_a > 1.0",
            ));
        }
        if !cfg.init_scale.is_finite() || cfg.init_scale <= 0.0 {
            return Err(FitError::InvalidConfig(
                "McmcConfig requires finite init_scale > 0.0",
            ));
        }

        if y.iter().any(|v| !v.is_finite()) {
            return Err(FitError::NonFiniteInput("y"));
        }
        loss.validate()?;
        report.objective.validate(y.len())?;

        // Recompile from report.params so bounds are always enforced even when `report`
        // came from a physical-space box-constrained solver (Trf / LbfgsB).
        let compiled = report.compiled.source_model.compile(&report.params)?;
        for prior in priors {
            prior.validate(compiled.mapping())?;
        }
        let mut phi0 = compiled.initial_phi().to_vec();
        let p = compiled.n_free();
        if p == 0 {
            return Err(FitError::NoFreeParameters);
        }
        // Clamp extreme latent coordinates (e.g. from exact boundary hits in Trf/LbfgsB)
        // away from +/-36 so `log_jacobian_det` is finite at walker initialization.
        for (j, val) in phi0.iter_mut().enumerate() {
            let param_idx = compiled.mapping().free_to_param[j];
            if let crate::params::ParamRole::Free { transform, .. } =
                compiled.mapping().roles[param_idx]
            {
                *val = match transform {
                    crate::params::BoundTransform::Box { .. } => val.clamp(-12.0, 12.0),
                    crate::params::BoundTransform::Lower(_) => val.max(-15.0),
                    crate::params::BoundTransform::Upper(_) => val.min(15.0),
                    crate::params::BoundTransform::Unconstrained => *val,
                };
            }
        }
        let n_walkers = if cfg.n_walkers == 0 {
            (2 * p + 2).max(16)
        } else {
            cfg.n_walkers
        };
        if n_walkers < 2 * p || n_walkers % 2 != 0 {
            return Err(FitError::InvalidConfig(
                "n_walkers must be even and >= 2 * n_free",
            ));
        }

        let m = x.len();
        let resolved = weights.resolve_whitening(y)?;
        let n_active_pts = match &resolved {
            ResolvedWeights::Diag(v) => v.iter().filter(|&&s| s > 0.0).count(),
            _ => m,
        };
        let (sqrt_weights, cov_cholesky) = match resolved {
            ResolvedWeights::Unweighted => (None, None),
            ResolvedWeights::Diag(v) => (Some(v), None),
            ResolvedWeights::Cholesky(l) => (None, Some(l)),
        };
        let obs_var = if report.objective == Objective::LeastSquares && report.scale_covar {
            if !loss.is_linear() {
                report.eval(x).map_or_else(
                    |_| report.reduced_chisq.unwrap_or(1.0).max(1e-30),
                    |fitted| {
                        let mut abs_r: Vec<f64> = (0..m)
                            .filter_map(|i| {
                                let swi = sqrt_weights.as_deref().map_or(1.0, |s| s[i]);
                                if sqrt_weights.is_some() && swi <= 0.0 {
                                    None
                                } else {
                                    Some((swi * (y[i] - fitted[i])).abs())
                                }
                            })
                            .collect();
                        if abs_r.is_empty() {
                            report.reduced_chisq.unwrap_or(1.0).max(1e-30)
                        } else {
                            abs_r.sort_by(f64::total_cmp);
                            let mid = abs_r.len() / 2;
                            let mad = if abs_r.len().is_multiple_of(2) {
                                0.5 * (abs_r[mid - 1] + abs_r[mid])
                            } else {
                                abs_r[mid]
                            };
                            let s = mad / 0.674_489_750_196_081_7;
                            if s > 1e-15 {
                                s * s
                            } else {
                                report.reduced_chisq.unwrap_or(1.0).max(1e-30)
                            }
                        }
                    },
                )
            } else {
                report.reduced_chisq.unwrap_or(1.0).max(1e-30)
            }
        } else {
            1.0
        };
        let use_marginal_sigma = cfg.marginalize_sigma
            && report.objective == Objective::LeastSquares
            && loss.is_linear()
            && n_active_pts > 0;

        let eval_log_prob = |phi: &[f64], scratch: &mut EvalScratch| -> f64 {
            let log_jac = compiled.mapping().log_jacobian_det(phi);
            if !log_jac.is_finite() {
                return f64::NEG_INFINITY;
            }
            let Ok(vals) = compiled.eval(scratch, x, phi) else {
                return f64::NEG_INFINITY;
            };
            let Ok(data_cost) = eval_scalar_cost_gls(
                vals,
                y,
                sqrt_weights.as_deref(),
                cov_cholesky.as_ref(),
                loss,
                &report.objective,
            ) else {
                return f64::NEG_INFINITY;
            };
            let prior_cost = if priors.is_empty() {
                0.0
            } else {
                match eval_priors_cost(priors, compiled.mapping(), scratch) {
                    Ok(c) => c,
                    Err(_) => return f64::NEG_INFINITY,
                }
            };
            let ll = if use_marginal_sigma {
                // Jeffreys prior p(sigma^2) ~ 1/sigma^2 -> marginal Student-t log-likelihood
                -0.5 * (n_active_pts as f64) * (2.0 * data_cost).max(1e-300).ln()
            } else if report.objective == Objective::LeastSquares {
                -data_cost / obs_var
            } else {
                -data_cost
            };
            let lp = ll - prior_cost + log_jac;
            if lp.is_finite() { lp } else { f64::NEG_INFINITY }
        };

        // Initialize walkers in a small ball around phi0 scaled by latent std devs.
        let mut init_rng = McmcRng::new(cfg.seed);
        let mut walkers: Vec<Vec<f64>> = Vec::with_capacity(n_walkers);
        let mut log_probs: Vec<f64> = Vec::with_capacity(n_walkers);
        let mut init_scratch = EvalScratch::new(&compiled, m);

        let same_latent = compiled.n_free() == report.compiled.n_free()
            && compiled
                .mapping()
                .free_to_param
                .iter()
                .zip(report.compiled.mapping().free_to_param.iter())
                .all(|(&a, &b)| {
                    compiled.mapping().names[a] == report.compiled.mapping().names[b]
                        && matches!(
                            (&compiled.mapping().roles[a], &report.compiled.mapping().roles[b]),
                            (
                                crate::params::ParamRole::Free { transform: ta, .. },
                                crate::params::ParamRole::Free { transform: tb, .. }
                            ) if ta == tb
                        )
                });

        let phi_scales: Vec<f64> = (0..p)
            .map(|j| {
                if same_latent {
                    let s = report.cov_phi[(j, j)].max(0.0).sqrt();
                    if s.is_finite() && s > 1e-12 {
                        return s;
                    }
                } else {
                    let param_idx = compiled.mapping().free_to_param[j];
                    let name = &compiled.mapping().names[param_idx];
                    let phys_s = report.uncertainties.get(name).copied().unwrap_or(0.0);
                    if let crate::params::ParamRole::Free { transform, .. } =
                        compiled.mapping().roles[param_idx]
                    {
                        let dtheta = transform.decode_jet2(phi0[j]).1.abs();
                        if phys_s.is_finite() && phys_s > 1e-12 && dtheta > 1e-9 {
                            return (phys_s / dtheta).min(0.5);
                        }
                    }
                }
                phi0[j].abs().max(1.0) * 1e-3
            })
            .collect();

        for w in 0..n_walkers {
            let mut phi_w = phi0.clone();
            let mut lp_w = f64::NEG_INFINITY;
            for attempt in 0..32 {
                let shrink = 0.5_f64.powi(attempt / 4);
                for j in 0..p {
                    let jitter = if w == 0 && attempt == 0 {
                        0.0
                    } else {
                        cfg.init_scale * shrink * phi_scales[j] * init_rng.next_normal()
                    };
                    phi_w[j] = phi0[j] + jitter;
                }
                lp_w = eval_log_prob(&phi_w, &mut init_scratch);
                if lp_w.is_finite() {
                    break;
                }
            }
            if !lp_w.is_finite() {
                phi_w.clone_from(&phi0);
                lp_w = eval_log_prob(&phi_w, &mut init_scratch);
            }
            if !lp_w.is_finite() {
                return Err(FitError::NonFiniteEvaluation);
            }
            walkers.push(phi_w);
            log_probs.push(lp_w);
        }

        let half = n_walkers / 2;
        let a = cfg.stretch_a;
        let pf = p as f64;

        // Per-walker retained physical traces for split-Rhat & ESS.
        let n_kept_per_walker = (cfg.n_steps - cfg.burn_in).div_ceil(cfg.thin);
        let n_total = report.param_names.len();
        let mut walker_traces: Vec<Vec<Vec<f64>>> =
            vec![Vec::with_capacity(n_kept_per_walker); n_walkers];
        let mut retained_lp: Vec<f64> = Vec::with_capacity(n_kept_per_walker * n_walkers);

        let mut total_proposals = 0_usize;
        let mut total_accepted = 0_usize;
        let mut stopped_early = false;
        let mut steps_completed = cfg.n_steps;

        // Avoid rayon work-stealing overhead and per-proposal EvalScratch churn on
        // fine-grained walker evaluations; only fan out across threads when each
        // half-step evaluates enough data points to amortize thread dispatch.
        #[cfg(feature = "parallel")]
        let use_parallel = half.saturating_mul(m) >= 32_768;
        let mut seq_scratch = EvalScratch::new(&compiled, m);
        let mut prop_buf = vec![0.0_f64; p];
        let mut theta = vec![0.0_f64; n_total];
        let mut tie_s = vec![0.0_f64; compiled.mapping().max_tie_arity.max(1)];

        for step in 0..cfg.n_steps {
            // Red-black two-half update: half 0 updates [0..half) using [half..n_walkers),
            // half 1 updates [half..n_walkers) using [0..half).
            for phase in 0..2_usize {
                let (active_start, partner_start) = if phase == 0 {
                    (0, half)
                } else {
                    (half, 0)
                };
                let step_seed = cfg
                    .seed
                    .wrapping_add(((step * 2 + phase + 1) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));

                #[cfg(feature = "parallel")]
                if use_parallel {
                    let updates: Vec<(Option<Vec<f64>>, f64, bool)> = (0..half)
                        .into_par_iter()
                        .map_init(
                            || (EvalScratch::new(&compiled, m), vec![0.0_f64; p]),
                            |(scratch, prop), local_i| {
                                let wi = active_start + local_i;
                                let mut rng = McmcRng::new(
                                    step_seed ^ ((wi as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)),
                                );
                                let partner = partner_start + rng.next_usize(half);
                                let u = rng.next_f64();
                                let z_sqrt = (a - 1.0) * u + 1.0;
                                let z = (z_sqrt * z_sqrt) / a;

                                for j in 0..p {
                                    let pj = walkers[partner][j];
                                    prop[j] = z * (walkers[wi][j] - pj) + pj;
                                }

                                let lp_prop = eval_log_prob(prop, scratch);
                                let lp_curr = log_probs[wi];
                                let log_acc = (pf - 1.0) * z.ln() + lp_prop - lp_curr;
                                let accept = lp_prop.is_finite()
                                    && (log_acc >= 0.0 || rng.next_f64().ln() < log_acc);
                                if accept {
                                    (Some(prop.clone()), lp_prop, true)
                                } else {
                                    (None, lp_curr, false)
                                }
                            },
                        )
                        .collect();

                    for (local_i, (new_phi, new_lp, acc)) in updates.into_iter().enumerate() {
                        let wi = active_start + local_i;
                        if let Some(phi_acc) = new_phi {
                            walkers[wi] = phi_acc;
                            log_probs[wi] = new_lp;
                        }
                        total_proposals += 1;
                        if acc {
                            total_accepted += 1;
                        }
                    }
                    continue;
                }

                // Zero-allocation in-place sequential half-step update.
                let (first_half, second_half) = walkers.split_at_mut(half);
                let (active_walkers, partner_walkers): (&mut [Vec<f64>], &[Vec<f64>]) =
                    if phase == 0 {
                        (first_half, second_half)
                    } else {
                        (second_half, first_half)
                    };
                for (local_i, active_w) in active_walkers.iter_mut().enumerate() {
                    let wi = active_start + local_i;
                    let mut rng = McmcRng::new(
                        step_seed ^ ((wi as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)),
                    );
                    let partner_local = rng.next_usize(half);
                    let partner_w = &partner_walkers[partner_local];
                    let u = rng.next_f64();
                    let z_sqrt = (a - 1.0) * u + 1.0;
                    let z = (z_sqrt * z_sqrt) / a;

                    for j in 0..p {
                        let pj = partner_w[j];
                        prop_buf[j] = z * (active_w[j] - pj) + pj;
                    }

                    let lp_prop = eval_log_prob(&prop_buf, &mut seq_scratch);
                    let lp_curr = log_probs[wi];
                    let log_acc = (pf - 1.0) * z.ln() + lp_prop - lp_curr;
                    let accept = lp_prop.is_finite()
                        && (log_acc >= 0.0 || rng.next_f64().ln() < log_acc);
                    total_proposals += 1;
                    if accept {
                        active_w.copy_from_slice(&prop_buf);
                        log_probs[wi] = lp_prop;
                        total_accepted += 1;
                    }
                }
            }

            if step >= cfg.burn_in && (step - cfg.burn_in).is_multiple_of(cfg.thin) {
                for w in 0..n_walkers {
                    compiled
                        .mapping()
                        .decode_values(&walkers[w], &mut theta, &mut tie_s);
                    walker_traces[w].push(theta.clone());
                    retained_lp.push(log_probs[w]);
                }
            }
            if let Some(ref cb) = self.callback
                && cb(step + 1) == CallbackAction::Stop
            {
                stopped_early = true;
                steps_completed = step + 1;
                break;
            }
        }

        // If stopped early during burn-in before any post-burn-in draw was recorded,
        // retain the final ensemble snapshot so callers still inspect valid current draws.
        if walker_traces.iter().all(Vec::is_empty) {
            for w in 0..n_walkers {
                compiled
                    .mapping()
                    .decode_values(&walkers[w], &mut theta, &mut tie_s);
                walker_traces[w].push(theta.clone());
                retained_lp.push(log_probs[w]);
            }
        }

        // Compute per-parameter summaries, split-Rhat, and ESS directly from walker_traces
        // before moving draws into `samples` (avoids cloning every draw Vec).
        let n_draws = walker_traces.iter().map(Vec::len).sum::<usize>();
        let mut summaries = BTreeMap::new();
        let mut col = Vec::with_capacity(n_draws);
        for (j, name) in report.param_names.iter().enumerate() {
            col.clear();
            for trace in &walker_traces {
                for draw in trace {
                    col.push(draw[j]);
                }
            }
            let mean = col.iter().sum::<f64>() / (col.len().max(1) as f64);
            let var = if col.len() > 1 {
                col.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>()
                    / ((col.len() - 1) as f64)
            } else {
                0.0
            };
            if !mean.is_finite() || !var.is_finite() {
                return Err(FitError::NonFiniteEvaluation);
            }
            let std = var.max(0.0).sqrt();
            col.sort_by(f64::total_cmp);

            let chains_j: Vec<Vec<f64>> = walker_traces
                .iter()
                .map(|tr| tr.iter().map(|d| d[j]).collect())
                .collect();
            let (r_hat, ess) = split_rhat_and_ess(&chains_j);

            summaries.insert(
                name.clone(),
                McmcParamSummary {
                    median: sorted_quantile(&col, 0.5),
                    mean,
                    std,
                    q16: sorted_quantile(&col, 0.16),
                    q84: sorted_quantile(&col, 0.84),
                    q025: sorted_quantile(&col, 0.025),
                    q975: sorted_quantile(&col, 0.975),
                    r_hat,
                    ess,
                },
            );
        }

        // Flatten samples across walkers and steps by moving draw Vecs without cloning.
        let mut samples = Vec::with_capacity(n_draws);
        for mut trace in walker_traces {
            samples.append(&mut trace);
        }

        let acceptance_fraction = if total_proposals > 0 {
            (total_accepted as f64) / (total_proposals as f64)
        } else {
            0.0
        };

        let chain = McmcChain {
            param_names: report.param_names.clone(),
            samples,
            log_prob: retained_lp,
            acceptance_fraction,
            n_walkers,
            n_steps: steps_completed,
            burn_in: cfg.burn_in.min(steps_completed),
            thin: cfg.thin,
            summaries,
            stopped_early,
        };
        chain.validate_finiteness()?;
        Ok(chain)
    }
}

impl McmcChain {
    /// Validate that all draws, log-probabilities, acceptance statistics, and per-parameter
    /// summaries are finite (and `r_hat` is not `NaN`).
    pub(crate) fn validate_finiteness(&self) -> Result<()> {
        let n_params = self.param_names.len();
        if self.samples.is_empty()
            || self.samples.len() != self.log_prob.len()
            || !self.acceptance_fraction.is_finite()
        {
            return Err(FitError::NonFiniteEvaluation);
        }
        for row in &self.samples {
            if row.len() != n_params || row.iter().any(|v| !v.is_finite()) {
                return Err(FitError::NonFiniteEvaluation);
            }
        }
        if self.log_prob.iter().any(|lp| !lp.is_finite()) {
            return Err(FitError::NonFiniteEvaluation);
        }
        if self.summaries.len() != n_params {
            return Err(FitError::NonFiniteEvaluation);
        }
        for name in &self.param_names {
            let Some(s) = self.summaries.get(name) else {
                return Err(FitError::NonFiniteEvaluation);
            };
            if !s.median.is_finite()
                || !s.mean.is_finite()
                || !s.std.is_finite()
                || !s.q16.is_finite()
                || !s.q84.is_finite()
                || !s.q025.is_finite()
                || !s.q975.is_finite()
                || !s.ess.is_finite()
                || s.r_hat.is_nan()
            {
                return Err(FitError::NonFiniteEvaluation);
            }
        }
        Ok(())
    }
}

/// Compute split-chain Gelman–Rubin $\hat{R}$ and Geyer initial-positive-sequence ESS.
pub(crate) fn split_rhat_and_ess(chains: &[Vec<f64>]) -> (f64, f64) {
    let n_chains = chains.len();
    if n_chains == 0 || chains[0].len() < 4 {
        return (1.0, (n_chains * chains.first().map_or(0, Vec::len)) as f64);
    }
    let half_len = chains[0].len() / 2;
    let m = 2 * n_chains;
    let n = half_len as f64;

    let mut split: Vec<&[f64]> = Vec::with_capacity(m);
    for c in chains {
        split.push(&c[..half_len]);
        split.push(&c[half_len..2 * half_len]);
    }

    let mut means = Vec::with_capacity(m);
    let mut vars = Vec::with_capacity(m);
    for s in &split {
        let mu = s.iter().sum::<f64>() / n;
        let v = s.iter().map(|&x| (x - mu) * (x - mu)).sum::<f64>() / (n - 1.0);
        means.push(mu);
        vars.push(v);
    }

    let grand_mean = means.iter().sum::<f64>() / (m as f64);
    let w = vars.iter().sum::<f64>() / (m as f64);
    let b = (n / ((m - 1) as f64))
        * means
            .iter()
            .map(|&mu| (mu - grand_mean) * (mu - grand_mean))
            .sum::<f64>();

    if w <= 1e-30 {
        return if b > 1e-30 {
            (f64::INFINITY, 1.0)
        } else {
            (1.0, (m * half_len) as f64)
        };
    }
    let var_plus = ((n - 1.0) / n) * w + b / n;
    let r_hat = (var_plus / w).max(1.0).sqrt();

    // Exact Geyer initial positive sequence over (0, 1), (2, 3), ... lag pairs
    // with no artificial lag cap (stops naturally at first non-positive pair).
    let max_lag = half_len;
    let r1_init = pooled_autocorr(&split, &means, var_plus, w, 1);
    let p0 = 1.0 + r1_init;
    let mut pair_sum = if p0 > 0.0 { p0 } else { 0.0 };
    let mut prev_pair = p0.max(0.0);
    let mut lag = 2_usize;
    while lag + 1 < max_lag {
        let r_even = pooled_autocorr(&split, &means, var_plus, w, lag);
        let r_odd = pooled_autocorr(&split, &means, var_plus, w, lag + 1);
        let pair = r_even + r_odd;
        if pair <= 0.0 {
            break;
        }
        let clipped = pair.min(prev_pair);
        pair_sum += clipped;
        prev_pair = clipped;
        lag += 2;
    }
    let tau = (2.0f64 * pair_sum + -1.0).max(1.0);
    let ess = ((m * half_len) as f64 / tau).clamp(1.0, (m * half_len) as f64);
    (r_hat, ess)
}

fn pooled_autocorr(
    split: &[&[f64]],
    means: &[f64],
    var_plus: f64,
    w: f64,
    lag: usize,
) -> f64 {
    let m = split.len() as f64;
    let n = split[0].len();
    if lag >= n || var_plus <= 1e-30 {
        return 0.0;
    }
    let mut cov_sum = 0.0_f64;
    for (s, &mu) in split.iter().zip(means.iter()) {
        let mut acc = 0.0_f64;
        for i in 0..(n - lag) {
            acc += (s[i] - mu) * (s[i + lag] - mu);
        }
        cov_sum += acc / (n as f64);
    }
    let mean_cov = cov_sum / m;
    1.0 - (w - mean_cov) / var_plus
}

pub(crate) struct McmcRng {
    state: u64,
    spare_normal: Option<f64>,
}

impl McmcRng {
    pub(crate) const fn new(seed: u64) -> Self {
        Self {
            state: seed,
            spare_normal: None,
        }
    }

    pub(crate) const fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub(crate) fn next_f64(&mut self) -> f64 {
        let u = ((self.next_u64() >> 11) as f64 + 0.5) * (1.0 / ((1_u64 << 53) as f64));
        u.clamp(1e-16, 1.0 - 1e-16)
    }

    pub(crate) const fn next_usize(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper
    }

    pub(crate) fn next_normal(&mut self) -> f64 {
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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deserialized_malformed_mcmc_chain_never_panics_or_returns_ok_nan() {
        let empty = McmcChain {
            param_names: vec!["a".to_owned(), "b".to_owned()],
            samples: Vec::new(),
            log_prob: Vec::new(),
            acceptance_fraction: 0.0,
            n_walkers: 2,
            n_steps: 10,
            burn_in: 5,
            thin: 1,
            summaries: BTreeMap::new(),
            stopped_early: false,
        };
        assert!(empty.quantile("a", 0.5).is_err());
        assert!(empty.eval_derived(&Tie::alias("a")).is_err());
        assert_eq!(empty.covariance().nrows(), 2);

        let ragged = McmcChain {
            samples: vec![vec![1.0], vec![2.0]],
            ..empty
        };
        assert!(matches!(
            ragged.quantile("b", 0.5),
            Err(FitError::LengthMismatch { .. })
        ));
        assert!(matches!(
            ragged.eval_derived(&Tie::alias("b")),
            Err(FitError::LengthMismatch { .. })
        ));
        let cov = ragged.covariance();
        assert_eq!((cov.nrows(), cov.ncols()), (2, 2));
    }

    #[test]
    fn extreme_finite_mcmc_samples_never_return_non_finite_quantile_or_summary() {
        let base = McmcChain {
            param_names: vec!["a".to_owned()],
            samples: vec![vec![-1e308], vec![1e308]],
            log_prob: vec![0.0, 0.0],
            acceptance_fraction: 0.5,
            n_walkers: 2,
            n_steps: 2,
            burn_in: 1,
            thin: 1,
            summaries: BTreeMap::new(),
            stopped_early: false,
        };
        let q50 = base
            .quantile("a", 0.5)
            .expect("opposite-sign extreme finite quantile should not overflow");
        assert!(q50.is_finite(), "expected finite median, got {q50}");
        assert!(q50.abs() <= 1e293, "unexpected median {q50}");

        let q25 = base
            .quantile("a", 0.25)
            .expect("interpolated extreme finite quantile should not overflow");
        assert!(q25.is_finite(), "expected finite q25, got {q25}");

        assert!(matches!(
            base.eval_derived(&Tie::alias("a")),
            Err(FitError::NonFiniteEvaluation)
        ));

        let sum_overflow = McmcChain {
            samples: vec![vec![1e308], vec![1e308]],
            ..base.clone()
        };
        assert!(matches!(
            sum_overflow.eval_derived(&Tie::alias("a")),
            Err(FitError::NonFiniteEvaluation)
        ));

        let var_overflow = McmcChain {
            samples: vec![vec![1e200], vec![1.1]],
            ..base
        };
        assert!(matches!(
            var_overflow.eval_derived(&Tie::alias("a")),
            Err(FitError::NonFiniteEvaluation)
        ));
    }

    #[test]
    fn ensemble_sampler_rejects_overflowing_posterior_summaries() {
        use crate::expr::Model;
        use crate::models::Constant;

        let cst = Constant::new("c_");
        let p_c0 = cst.c0();
        let model = Model::leaf(cst);
        let x = [0.0_f64, 1.0, 2.0];
        let y = [1e308_f64, 1e308, 1e308];
        let mut params = model.make_params().unwrap();
        params.set(&p_c0, 1e308).unwrap();
        let weights = Weights::Sigma(vec![1.0; 3]);
        let rep = model
            .fit(&params, &x, &y)
            .weights(weights.clone())
            .run()
            .unwrap();

        let cfg = McmcConfig::default()
            .with_n_walkers(4)
            .with_n_steps(3)
            .with_burn_in(1);
        assert!(matches!(
            EnsembleSampler::new(cfg).sample_report(&rep, &x, &y, &weights),
            Err(FitError::NonFiniteEvaluation)
        ));
    }
}
