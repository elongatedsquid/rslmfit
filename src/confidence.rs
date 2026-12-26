//! Asymmetric 1D profile-likelihood / profile-$\chi^2$ confidence intervals
//! and 2D multi-parameter $\chi^2(2)$ / $F(2, \text{dof})$ confidence contours.
//!
//! Unlike symmetric Wald intervals ($\hat{\theta} \pm t\,\sigma$), profile
//! intervals and profile contour grids fix target parameter(s) at trial coordinates
//! while re-optimizing all remaining free parameters, capturing true nonlinear
//! asymmetry and parameter banana-correlations.

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};
use statrs::distribution::{ChiSquared, ContinuousCDF, FisherSnedecor, Normal};

use crate::autodiff::{Dual, Jet2};
use crate::constraints::{AugmentedLagrangian, Constraint};
use crate::error::{FitError, Result};
use crate::objective::{Loss, Objective, Weights};
use crate::params::{NonlinearTie, ParamKey, ParamRole, Parameters, ScalarTieKernel, Tie};
use crate::report::FitReport;
use crate::solvers::{PoissonFisher, TrustRegionLm};

/// Options controlling 1D and 2D profile-likelihood / profile-$\chi^2$ scans.
///
/// # Example
/// ```
/// use rslmfit::models::Linear;
/// use rslmfit::{Model, ProfileOptions, Weights};
///
/// let line = Linear::new("l_");
/// let model = Model::leaf(line.clone());
/// let params = model.make_params().unwrap();
/// let x = [0.0, 1.0, 2.0, 3.0, 4.0];
/// let y = [1.1, 2.9, 5.1, 6.9, 9.0];
///
/// let report = model.fit(&params, &x, &y).run().unwrap();
/// let ci = report
///     .profile_confidence_interval(
///         line.slope(),
///         &x,
///         &y,
///         &ProfileOptions::default().with_weights(Weights::Unweighted).with_confidence(0.95),
///     )
///     .unwrap();
/// assert!(ci.lower < ci.best && ci.best < ci.upper);
/// ```
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ProfileOptions {
    /// Residual weighting scheme used when re-optimizing nuisance parameters.
    pub weights: Weights,
    /// Robust M-estimator loss function used for least-squares profile scans.
    pub loss: Loss,
    /// Statistical objective ([`Objective::LeastSquares`] or [`Objective::PoissonCash`]).
    pub objective: Objective,
    /// Gaussian-equivalent significance level in standard deviations (e.g. `1.0` for 68.3%, `2.0` for 95.4%).
    pub sigma_level: f64,
    /// Optional explicit coverage probability in `(0, 1)` (e.g. `0.95` for 95%).
    /// When `Some(p)`, overrides `sigma_level`.
    pub confidence: Option<f64>,
    /// Number of jointly estimated parameters $k \ge 1$ for simultaneous confidence
    /// regions (`1` for marginal 1D intervals, `2` for 2D joint regions, etc.).
    pub joint_params: usize,
    /// When `true`, force `self.loss` even when `self.loss == Loss::Linear` instead of
    /// inheriting the [`FitReport`]'s fitted loss (set automatically by [`Self::with_loss`]).
    #[cfg_attr(feature = "serde", serde(default))]
    pub override_loss: bool,
    /// When `true`, force `self.objective` even when `self.objective == Objective::LeastSquares`
    /// instead of inheriting the [`FitReport`]'s fitted objective (set automatically by
    /// [`Self::with_objective`]).
    #[cfg_attr(feature = "serde", serde(default))]
    pub override_objective: bool,
}

impl Default for ProfileOptions {
    fn default() -> Self {
        Self {
            weights: Weights::Unweighted,
            loss: Loss::Linear,
            objective: Objective::LeastSquares,
            sigma_level: 1.0,
            confidence: None,
            joint_params: 1,
            override_loss: false,
            override_objective: false,
        }
    }
}

impl ProfileOptions {
    /// Construct [`ProfileOptions`] explicitly inheriting `loss` and `objective` from `report`.
    #[must_use]
    pub fn from_report<X: Copy + Send + Sync + 'static>(
        report: &FitReport<X>,
        weights: Weights,
    ) -> Self {
        Self {
            weights,
            loss: report.loss(),
            objective: report.objective().clone(),
            sigma_level: 1.0,
            confidence: None,
            joint_params: 1,
            override_loss: true,
            override_objective: true,
        }
    }

    /// Construct [`ProfileOptions`] with default settings and an explicit coverage probability
    /// `confidence` in `(0, 1)` (e.g. `ProfileOptions::confidence(0.95)`).
    #[must_use]
    pub fn confidence(confidence: f64) -> Self {
        Self::default().with_confidence(confidence)
    }

    /// Set the residual weighting scheme for profile re-optimization.
    #[must_use]
    pub fn with_weights(mut self, weights: Weights) -> Self {
        self.weights = weights;
        self
    }

    /// Set the robust M-estimator [`Loss`] for least-squares profile scans.
    #[must_use]
    pub const fn with_loss(mut self, loss: Loss) -> Self {
        self.loss = loss;
        self.override_loss = true;
        self
    }

    /// Set the statistical [`Objective`] (`LeastSquares`, `PoissonCash`, etc.).
    #[must_use]
    pub fn with_objective(mut self, objective: Objective) -> Self {
        self.objective = objective;
        self.override_objective = true;
        self
    }

    const fn effective_loss(&self, report_loss: Loss) -> Loss {
        if self.override_loss || !self.loss.is_linear() {
            self.loss
        } else {
            report_loss
        }
    }

    fn effective_objective<'a>(&'a self, report_obj: &'a Objective) -> &'a Objective {
        if self.override_objective || self.objective != Objective::LeastSquares {
            &self.objective
        } else {
            report_obj
        }
    }

    /// Set the significance level in Gaussian $\sigma$ units (clears any explicit `confidence`).
    #[must_use]
    pub const fn with_sigma_level(mut self, sigma_level: f64) -> Self {
        self.sigma_level = sigma_level;
        self.confidence = None;
        self
    }

    /// Set an explicit coverage probability in `(0, 1)` (overrides `sigma_level`).
    #[must_use]
    pub const fn with_confidence(mut self, confidence: f64) -> Self {
        self.confidence = Some(confidence);
        self
    }

    /// Set the number of jointly estimated parameters $k \ge 1$ for simultaneous confidence regions.
    #[must_use]
    pub const fn with_joint_params(mut self, joint_params: usize) -> Self {
        self.joint_params = joint_params;
        self
    }
}

/// Result of a 1D profile-likelihood / profile-$\chi^2$ confidence interval scan.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ProfileInterval {
    /// Name of the profiled parameter.
    pub param: String,
    /// Best-fit parameter value from the converged [`FitReport`].
    pub best: f64,
    /// Lower confidence bound (may equal the parameter's lower box bound).
    pub lower: f64,
    /// Upper confidence bound (may equal the parameter's upper box bound).
    pub upper: f64,
    /// Effective Gaussian $\sigma$ level corresponding to `confidence`.
    pub sigma_level: f64,
    /// Coverage probability in `(0, 1)` corresponding to the interval.
    pub confidence: f64,
    /// Critical statistic increase $\Delta S_{\text{crit}}$ defining the interval endpoints.
    pub critical_delta: f64,
    /// `true` if the lower scan hit the parameter's lower box bound before reaching `critical_delta`.
    pub lower_at_bound: bool,
    /// `true` if the upper scan hit the parameter's upper box bound before reaching `critical_delta`.
    pub upper_at_bound: bool,
}

/// Closed-form 2D joint confidence ellipse boundary in `(param_x, param_y)` space,
/// scaled by the exact 2-parameter $\chi^2(2)$ or $2 F(2, \text{dof})$ critical quantile.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ConfidenceContour2D {
    /// Name of the parameter on the horizontal axis.
    pub param_x: String,
    /// Name of the parameter on the vertical axis.
    pub param_y: String,
    /// Best-fit value of `param_x` (ellipse center $x$).
    pub center_x: f64,
    /// Best-fit value of `param_y` (ellipse center $y$).
    pub center_y: f64,
    /// Coverage probability in `(0, 1)`.
    pub confidence: f64,
    /// Squared Mahalanobis radius ($\chi^2_{2, p}$ or $2 F_{2, \text{dof}, p}$) scaling the ellipse.
    pub critical_sq: f64,
    /// Ordered `(x, y)` boundary vertices tracing the closed confidence ellipse.
    pub points: Vec<(f64, f64)>,
}

/// 2D nonlinear profile-$\chi^2$ / profile-deviance surface across `grid_x` $\times$ `grid_y`.
///
/// Pairs $\Delta S(\theta_x, \theta_y)$ with the exact 2-parameter
/// $\chi^2(2)$ or $2 s^2 F(2, \text{dof})$ contour threshold.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ProfileContourGrid2D {
    /// Name of the parameter scanned along columns (`grid_x`).
    pub param_x: String,
    /// Name of the parameter scanned along rows (`grid_y`).
    pub param_y: String,
    /// Horizontal grid coordinates for `param_x`.
    pub grid_x: Vec<f64>,
    /// Vertical grid coordinates for `param_y`.
    pub grid_y: Vec<f64>,
    /// Row-major (`grid_y.len()` rows of `grid_x.len()` columns) profile $\Delta S(x_j, y_i) \ge 0$.
    pub delta_stat: Vec<Vec<f64>>,
    /// Critical $\Delta S$ contour threshold for the requested `confidence`.
    pub critical_delta: f64,
    /// Coverage probability in `(0, 1)`.
    pub confidence: f64,
}

fn resolve_profile_threshold(
    dof: usize,
    reduced_chisq: Option<f64>,
    scale_covar: bool,
    eff_objective: &Objective,
    options: &ProfileOptions,
    min_joint_params: usize,
) -> Result<(f64, f64, f64, f64)> {
    if options.joint_params == 0 || options.joint_params > 10_000 {
        return Err(FitError::InvalidConfig(
            "ProfileOptions::joint_params must be in 1..=10_000",
        ));
    }
    let k = options.joint_params.max(min_joint_params);
    let (confidence, eq_sigma) = if let Some(c) = options.confidence {
        FitReport::<f64>::validate_confidence(c)?;
        let norm = Normal::new(0.0, 1.0)
            .map_err(|_| FitError::InvalidConfig("failed to construct standard normal"))?;
        let eq_s = norm.inverse_cdf(0.5f64 * c + 0.5);
        (c, eq_s)
    } else {
        if !options.sigma_level.is_finite() || options.sigma_level <= 0.0 {
            return Err(FitError::InvalidConfig(
                "ProfileOptions::sigma_level must be finite and strictly positive",
            ));
        }
        let c = crate::special::erf(options.sigma_level * std::f64::consts::FRAC_1_SQRT_2);
        (c, options.sigma_level)
    };
    if !eq_sigma.is_finite() {
        return Err(FitError::InvalidConfig(
            "ProfileOptions threshold overflowed to non-finite",
        ));
    }

    let p_clamped = confidence.clamp(1e-15, 1.0 - 1e-15);
    let use_f = matches!(eff_objective, Objective::LeastSquares) && scale_covar;

    if !use_f {
        let crit = if options.confidence.is_none() && k == 1 {
            eq_sigma * eq_sigma
        } else {
            let chi2 = ChiSquared::new(k as f64)
                .map_err(|_| FitError::InvalidConfig("invalid chi-square degrees of freedom"))?;
            chi2.inverse_cdf(p_clamped)
        };
        if !crit.is_finite() {
            return Err(FitError::InvalidConfig(
                "ProfileOptions threshold overflowed to non-finite",
            ));
        }
        Ok((confidence, eq_sigma, crit, crit.sqrt()))
    } else {
        if dof == 0 {
            return Err(FitError::InvalidConfig(
                "profile confidence interval with estimated variance requires dof > 0",
            ));
        }
        let s2 = reduced_chisq.unwrap_or(1.0).max(1e-12);
        let unscaled = if options.confidence.is_some() || eq_sigma <= 7.5 {
            let f_dist = FisherSnedecor::new(k as f64, dof as f64).map_err(|_| {
                FitError::InvalidConfig("invalid F-distribution degrees of freedom")
            })?;
            (k as f64) * f_dist.inverse_cdf(p_clamped)
        } else if k == 1 {
            eq_sigma * eq_sigma
        } else {
            let chi2 = ChiSquared::new(k as f64)
                .map_err(|_| FitError::InvalidConfig("invalid chi-square degrees of freedom"))?;
            chi2.inverse_cdf(p_clamped)
        };
        let scaled = unscaled * s2;
        if !unscaled.is_finite() || !scaled.is_finite() {
            return Err(FitError::InvalidConfig(
                "ProfileOptions threshold overflowed to non-finite",
            ));
        }
        Ok((confidence, eq_sigma, scaled, unscaled.sqrt()))
    }
}

impl<X: Copy + Send + Sync + 'static> FitReport<X> {
    fn eval_fixed_profile_delta_from(
        &self,
        base_params: &Parameters,
        fixed_pairs: &[(&str, f64)],
        x: &[X],
        y: &[f64],
        options: &ProfileOptions,
    ) -> Option<(f64, Parameters)> {
        let eff_loss = options.effective_loss(self.loss);
        let eff_obj = options.effective_objective(&self.objective);
        let mut p_fixed = base_params.clone();
        for &(name, val) in fixed_pairs {
            p_fixed.fix(name, val).ok()?;
        }
        // Nudge any free nuisance parameter sitting exactly on a finite box bound slightly
        // interior so smooth latent-bijection sub-solvers do not stall with dtheta/dphi = 0.
        nudge_exact_bound_free_params(&mut p_fixed);
        let compiled = self.compiled.source_model.compile(&p_fixed).ok()?;
        if compiled.n_free() == 0 {
            let mut sc = crate::tape::EvalScratch::new(&compiled, x.len());
            let _ = compiled.eval(&mut sc, x, &[]).ok()?;
            let resolved_w = options.weights.resolve_whitening(y).ok()?;
            let (sw, cov_l) = match &resolved_w {
                crate::objective::ResolvedWeights::Unweighted => (None, None),
                crate::objective::ResolvedWeights::Diag(v) => (Some(v.as_slice()), None),
                crate::objective::ResolvedWeights::Cholesky(l) => (None, Some(l)),
            };
            let c_data = crate::solvers::common::eval_scalar_cost_gls(
                &sc.reg_vals[..x.len()],
                y,
                sw,
                cov_l,
                eff_loss,
                eff_obj,
            )
            .ok()?;
            let c_prior = if self.priors.is_empty() {
                0.0
            } else {
                crate::prior::eval_priors_cost(&self.priors, compiled.mapping(), &sc).ok()?
            };
            return Some((
                (2.0f64 * (c_data + c_prior) + -self.objective_cost).max(0.0),
                p_fixed,
            ));
        }
        let builder = self
            .compiled
            .source_model
            .fit(&p_fixed, x, y)
            .weights(options.weights.clone())
            .loss(eff_loss)
            .objective(eff_obj.clone())
            .priors(self.priors.clone())
            .scale_covar(self.scale_covar);
        let rep = match eff_obj {
            Objective::PoissonCash | Objective::PoissonWStat { .. } => builder
                .solver(PoissonFisher::default().with_max_iter(100))
                .run()
                .ok()?,
            _ => builder
                .solver(TrustRegionLm::default().with_max_iter(100))
                .run()
                .ok()?,
        };
        let mut next_warm = self.params.clone();
        for pname in &self.param_names {
            if let (Ok(v), Ok(entry)) = (rep.value(pname.as_str()), next_warm.get_mut(pname.as_str()))
                && entry.vary
                && entry.tie.is_none()
            {
                entry.value = v.clamp(entry.min, entry.max);
            }
        }
        Some(((rep.objective_cost - self.objective_cost).max(0.0), next_warm))
    }

    fn eval_fixed_profile_delta(
        &self,
        fixed_pairs: &[(&str, f64)],
        x: &[X],
        y: &[f64],
        options: &ProfileOptions,
    ) -> Option<f64> {
        self.eval_fixed_profile_delta_from(&self.params, fixed_pairs, x, y, options)
            .map(|(d, _)| d)
    }

    /// Compute an asymmetric 1D profile confidence interval for `key` using
    /// Venzon–Moolgavkar (1988) tangent predictor continuation and safeguarded
    /// $\sqrt{\Delta S}$-secant refinement.
    ///
    /// Re-optimizes all other free parameters at each trial value of `key`
    /// until the profile statistic increases by the exact critical threshold $\Delta S$:
    /// - `Objective::PoissonCash`, `Objective::PoissonWStat`, or known-variance WLS:
    ///   $\Delta S = \chi^2_1(p)$ (Wilks' theorem).
    /// - Scaled unweighted OLS (`scale_covar = true`): $\Delta \chi^2 = F_{1, \text{dof}}(p) \cdot s^2$.
    ///
    /// # References
    /// - Venzon, D. J., & Moolgavkar, S. H. (1988), *"A method for computing
    ///   profile-likelihood-based confidence intervals"*, *J. R. Stat. Soc. Ser. C
    ///   (Appl. Stat.)* 37(1), 87–94 (<https://doi.org/10.2307/2347496>).
    pub fn profile_confidence_interval(
        &self,
        key: impl ParamKey,
        x: &[X],
        y: &[f64],
        options: &ProfileOptions,
    ) -> Result<ProfileInterval> {
        if x.len() != y.len() {
            return Err(FitError::LengthMismatch {
                field: "y",
                expected: x.len(),
                got: y.len(),
            });
        }
        if y.iter().any(|v| !v.is_finite()) {
            return Err(FitError::NonFiniteInput("y"));
        }
        let eff_loss = options.effective_loss(self.loss);
        let eff_obj = options.effective_objective(&self.objective);
        eff_loss.validate()?;
        eff_obj.validate(y.len())?;
        let (confidence, sigma_level, delta_target, step_mult) = resolve_profile_threshold(
            self.dof,
            self.reduced_chisq,
            self.scale_covar,
            eff_obj,
            options,
            1,
        )?;

        let name = key.as_param_name();
        let best = self.value(name)?;
        if !best.is_finite() {
            return Err(FitError::NonFiniteEvaluation);
        }
        let param_idx = self
            .compiled
            .mapping
            .index_of(name)
            .ok_or_else(|| FitError::UnknownParameter(name.to_owned()))?;
        if !matches!(self.compiled.mapping.roles[param_idx], ParamRole::Free { .. }) {
            return Err(FitError::InvalidConfig(
                "profile_confidence_interval requires a free (unfixed, untied) target parameter",
            ));
        }
        let p_meta = self
            .params
            .get(name)
            .ok_or_else(|| FitError::UnknownParameter(name.to_owned()))?;
        let min_b = p_meta.min;
        let max_b = p_meta.max;

        let raw_stderr = self.stderr(name)?;
        if !raw_stderr.is_finite() {
            return Err(FitError::NonFiniteEvaluation);
        }
        let stderr = raw_stderr.max(1e-5 * best.abs().max(1.0));
        // Venzon & Moolgavkar (1988) first-order tangent d(eta)/d(psi) = Cov(eta, psi) / Var(psi)
        let var_psi = self.covariance[(param_idx, param_idx)];
        let tangent: Vec<f64> = if var_psi.is_finite() && var_psi > 1e-30 {
            (0..self.param_names.len())
                .map(|j| {
                    if j == param_idx {
                        1.0
                    } else {
                        self.covariance[(j, param_idx)] / var_psi
                    }
                })
                .collect()
        } else {
            vec![0.0; self.param_names.len()]
        };

        let predict_warm = |anchor_val: f64, anchor_params: &Parameters, cand_val: f64| -> Parameters {
            let d_psi = cand_val - anchor_val;
            let mut pred = anchor_params.clone();
            if !d_psi.is_finite() {
                return pred;
            }
            for (j, pname) in self.param_names.iter().enumerate() {
                if j == param_idx || tangent[j] == 0.0 {
                    continue;
                }
                if let Ok(entry) = pred.get_mut(pname.as_str())
                    && entry.vary
                    && entry.tie.is_none()
                {
                    let next_v = tangent[j] * d_psi + entry.value;
                    if next_v.is_finite() {
                        entry.value = next_v.clamp(entry.min, entry.max);
                    }
                }
            }
            pred
        };

        let find_bound = |dir: f64, limit: f64| -> Result<(f64, bool)> {
            let has_finite_limit = limit.is_finite();
            let numeric_ceiling = if dir > 0.0 { f64::MAX } else { f64::MIN };
            if !has_finite_limit
                && ((dir > 0.0 && best >= f64::MAX) || (dir < 0.0 && best <= f64::MIN))
            {
                return Err(FitError::NonFiniteEvaluation);
            }
            let mut lo_v = best;
            let mut lo_d = 0.0_f64;
            let mut lo_params = self.params.clone();
            let mut step = stderr * step_mult;
            let mut hi_v = best;
            let mut hi_d: Option<f64> = None;
            let mut bracketed = false;
            let mut ever_hit_ceiling = false;

            for _ in 0..16 {
                let raw_cand = dir * step + best;
                let (cand, hit_limit, hit_ceiling) = if has_finite_limit
                    && ((dir > 0.0 && raw_cand >= limit) || (dir < 0.0 && raw_cand <= limit))
                {
                    (limit, true, false)
                } else if !raw_cand.is_finite()
                    || (dir > 0.0 && raw_cand >= f64::MAX)
                    || (dir < 0.0 && raw_cand <= f64::MIN)
                {
                    (numeric_ceiling, false, true)
                } else {
                    (raw_cand, false, false)
                };
                ever_hit_ceiling |= hit_ceiling;

                if hit_ceiling && (cand - lo_v).abs() == 0.0 {
                    return Err(FitError::NonFiniteEvaluation);
                }

                let warm = predict_warm(lo_v, &lo_params, cand);
                if let Some((d, solved_p)) =
                    self.eval_fixed_profile_delta_from(&warm, &[(name, cand)], x, y, options)
                {
                    if d >= delta_target {
                        hi_v = cand;
                        hi_d = Some(d);
                        bracketed = true;
                        break;
                    }
                    lo_v = cand;
                    lo_d = d;
                    lo_params = solved_p;
                } else {
                    hi_v = cand;
                    hi_d = None;
                    bracketed = true;
                    break;
                }
                if hit_limit {
                    return Ok((limit, true));
                }
                if hit_ceiling {
                    return Err(FitError::NonFiniteEvaluation);
                }
                step *= 2.0;
            }

            if !bracketed {
                return Ok((lo_v, false));
            }

            let tol = 1e-5 * stderr;
            let g_target = delta_target.max(0.0).sqrt();
            for iter in 0..24 {
                if (hi_v - lo_v).abs() <= tol {
                    break;
                }
                // Safeguarded secant step in sqrt(Delta S) space (exact in 1 step on quadratic
                // profiles), falling back to bisection every 4th step or when hi_d is infeasible.
                let frac = if iter % 4 != 3
                    && let Some(hd) = hi_d
                {
                    let g_lo = lo_d.max(0.0).sqrt();
                    let g_hi = hd.max(0.0).sqrt();
                    if g_hi > g_lo + 1e-14 {
                        ((g_target - g_lo) / (g_hi - g_lo)).clamp(0.15, 0.85)
                    } else {
                        0.5
                    }
                } else {
                    0.5
                };
                let diff = hi_v - lo_v;
                let trial = if diff.is_finite() {
                    frac * diff + lo_v
                } else {
                    (1.0 - frac) * lo_v + frac * hi_v
                };
                let warm = predict_warm(lo_v, &lo_params, trial);
                if let Some((d, solved_p)) =
                    self.eval_fixed_profile_delta_from(&warm, &[(name, trial)], x, y, options)
                {
                    if d >= delta_target {
                        hi_v = trial;
                        hi_d = Some(d);
                    } else {
                        lo_v = trial;
                        lo_d = d;
                        lo_params = solved_p;
                    }
                } else {
                    hi_v = trial;
                    hi_d = None;
                }
            }
            if ever_hit_ceiling && hi_d.is_none() {
                return Err(FitError::NonFiniteEvaluation);
            }
            let mid = 0.5_f64 * lo_v + 0.5 * hi_v;
            if !mid.is_finite() {
                return Err(FitError::NonFiniteEvaluation);
            }
            Ok((mid, false))
        };

        let (lower, lower_at_bound) = find_bound(-1.0, min_b)?;
        let (upper, upper_at_bound) = find_bound(1.0, max_b)?;
        if !best.is_finite() || !lower.is_finite() || !upper.is_finite() {
            return Err(FitError::NonFiniteEvaluation);
        }

        Ok(ProfileInterval {
            param: name.to_owned(),
            best,
            lower,
            upper,
            sigma_level,
            confidence,
            critical_delta: delta_target,
            lower_at_bound,
            upper_at_bound,
        })
    }

    /// Compute an exact asymmetric 1D profile-likelihood / profile-$\chi^2$ confidence interval
    /// for an arbitrary linear or nonlinear **derived quantity** $g(\boldsymbol{\theta})$ defined
    /// by `expr` (e.g. via [`crate::tie_expr!`]).
    ///
    /// Uses Chen & Jennrich (2002) Lagrange-projected continuation with Venzon–Moolgavkar (1988)
    /// tangent warm-starting $\frac{\mathrm{d}\hat{\boldsymbol{\theta}}}{\mathrm{d}c} =
    /// \frac{\boldsymbol{\Sigma}_\theta \nabla g}{\nabla g^T \boldsymbol{\Sigma}_\theta \nabla g}$
    /// and [`AugmentedLagrangian`] equality-constrained re-optimization $g(\boldsymbol{\theta}) = c$.
    ///
    /// # References
    /// - Chen, J.-S., & Jennrich, R. I. (2002), *"Simple accurate approximation of likelihood
    ///   profiles"*, *J. Comput. Graph. Stat.* 11(3), 714–732
    ///   (<https://doi.org/10.1198/106186002493>).
    /// - Venzon, D. J., & Moolgavkar, S. H. (1988), *"A method for computing
    ///   profile-likelihood-based confidence intervals"*, *J. R. Stat. Soc. Ser. C* 37(1),
    ///   87–94 (<https://doi.org/10.2307/2347496>).
    pub fn profile_derived_interval(
        &self,
        label: &str,
        expr: &Tie,
        x: &[X],
        y: &[f64],
        options: &ProfileOptions,
    ) -> Result<ProfileInterval> {
        if x.len() != y.len() {
            return Err(FitError::LengthMismatch {
                field: "y",
                expected: x.len(),
                got: y.len(),
            });
        }
        if y.iter().any(|v| !v.is_finite()) {
            return Err(FitError::NonFiniteInput("y"));
        }
        let eff_loss = options.effective_loss(self.loss);
        let eff_obj = options.effective_objective(&self.objective);
        eff_loss.validate()?;
        eff_obj.validate(y.len())?;
        let (confidence, sigma_level, delta_target, step_mult) = resolve_profile_threshold(
            self.dof,
            self.reduced_chisq,
            self.scale_covar,
            eff_obj,
            options,
            1,
        )?;

        let (best, grad) = eval_tie_value_and_grad(expr, &self.params, &self.param_names)?;
        let n_total = self.param_names.len();
        let mut sigma_g = vec![0.0_f64; n_total];
        let mut var_g = 0.0_f64;
        for i in 0..n_total {
            let mut acc = 0.0_f64;
            for j in 0..n_total {
                if grad[j] != 0.0 {
                    acc += self.covariance[(i, j)] * grad[j];
                }
            }
            sigma_g[i] = acc;
            var_g += grad[i] * acc;
        }
        if !var_g.is_finite() || var_g <= 1e-30 {
            return Err(FitError::InvalidConfig(
                "profile_derived_interval requires a derived expression with positive variance depending on free parameters",
            ));
        }
        let stderr = var_g.sqrt().max(16.0 * f64::EPSILON * best.abs());
        let inv_scale = 1.0 / stderr.max(1e-6 * best.abs().max(1.0));
        let tangent: Vec<f64> = sigma_g.iter().map(|&sg| sg / var_g).collect();

        let predict_warm = |anchor_c: f64, anchor_params: &Parameters, cand_c: f64| -> Parameters {
            let dc = cand_c - anchor_c;
            let mut pred = anchor_params.clone();
            if dc.is_finite() {
                for (j, pname) in self.param_names.iter().enumerate() {
                    if tangent[j] == 0.0 {
                        continue;
                    }
                    if let Ok(entry) = pred.get_mut(pname.as_str())
                        && entry.vary
                        && entry.tie.is_none()
                    {
                        let next_v = tangent[j] * dc + entry.value;
                        if next_v.is_finite() {
                            entry.value = next_v.clamp(entry.min, entry.max);
                        }
                    }
                }
            }
            nudge_exact_bound_free_params(&mut pred);
            pred
        };

        let eval_at_c = |warm_p: &Parameters, cand_c: f64| -> Option<(f64, Parameters)> {
            if !cand_c.is_finite() {
                return None;
            }
            let eq_con = build_scaled_tie_eq_constraint(expr, cand_c, inv_scale);
            let builder = self
                .compiled
                .source_model
                .fit(warm_p, x, y)
                .weights(options.weights.clone())
                .loss(eff_loss)
                .objective(eff_obj.clone())
                .priors(self.priors.clone())
                .scale_covar(self.scale_covar);
            let rep = match eff_obj {
                Objective::PoissonCash | Objective::PoissonWStat { .. } => builder
                    .solver(
                        AugmentedLagrangian::new(
                            PoissonFisher::default().with_max_iter(100),
                            vec![eq_con],
                        )
                        .with_tol(1e-5),
                    )
                    .run()
                    .ok()?,
                _ => builder
                    .solver(
                        AugmentedLagrangian::new(
                            TrustRegionLm::default().with_max_iter(100),
                            vec![eq_con],
                        )
                        .with_tol(1e-5),
                    )
                    .run()
                    .ok()?,
            };
            let achieved = eval_tie_value(expr, &rep.params).ok()?;
            let rel_err = (achieved - cand_c) * inv_scale;
            if !rel_err.is_finite() || rel_err.abs() > 1e-3 {
                return None;
            }
            let mut next_warm = self.params.clone();
            for pname in &self.param_names {
                if let (Ok(v), Ok(entry)) =
                    (rep.value(pname.as_str()), next_warm.get_mut(pname.as_str()))
                    && entry.vary
                    && entry.tie.is_none()
                {
                    entry.value = v.clamp(entry.min, entry.max);
                }
            }
            Some(((rep.objective_cost - self.objective_cost).max(0.0), next_warm))
        };

        let find_dir = |dir: f64| -> Result<(f64, bool)> {
            if (dir > 0.0 && best >= f64::MAX) || (dir < 0.0 && best <= f64::MIN) {
                return Err(FitError::NonFiniteEvaluation);
            }
            let numeric_ceiling = if dir > 0.0 { f64::MAX } else { f64::MIN };
            let mut lo_c = best;
            let mut lo_d = 0.0_f64;
            let mut lo_params = self.params.clone();
            let mut step = stderr * step_mult;
            let mut hi_c = best;
            let mut hi_d: Option<f64> = None;
            let mut bracketed = false;
            let mut hit_infeasible = false;
            let mut ever_hit_ceiling = false;

            for _ in 0..14 {
                let raw_cand = dir * step + best;
                let (cand, hit_ceiling) = if !raw_cand.is_finite()
                    || (dir > 0.0 && raw_cand >= f64::MAX)
                    || (dir < 0.0 && raw_cand <= f64::MIN)
                {
                    (numeric_ceiling, true)
                } else {
                    (raw_cand, false)
                };
                ever_hit_ceiling |= hit_ceiling;
                if hit_ceiling && (cand - lo_c).abs() == 0.0 {
                    return Err(FitError::NonFiniteEvaluation);
                }
                let warm = predict_warm(lo_c, &lo_params, cand);
                if let Some((d, solved_p)) = eval_at_c(&warm, cand) {
                    if d >= delta_target {
                        hi_c = cand;
                        hi_d = Some(d);
                        bracketed = true;
                        break;
                    }
                    lo_c = cand;
                    lo_d = d;
                    lo_params = solved_p;
                } else {
                    hi_c = cand;
                    hi_d = None;
                    bracketed = true;
                    hit_infeasible = true;
                    break;
                }
                if hit_ceiling {
                    return Err(FitError::NonFiniteEvaluation);
                }
                step *= 2.0;
            }

            if !bracketed {
                return Ok((lo_c, false));
            }

            let tol = 1e-4 * stderr;
            let g_target = delta_target.max(0.0).sqrt();
            let mut infeasible_wall = hit_infeasible;
            for iter in 0..20 {
                if (hi_c - lo_c).abs() <= tol {
                    break;
                }
                let frac = if iter % 4 != 3
                    && let Some(hd) = hi_d
                {
                    let g_lo = lo_d.max(0.0).sqrt();
                    let g_hi = hd.max(0.0).sqrt();
                    if g_hi > g_lo + 1e-14 {
                        ((g_target - g_lo) / (g_hi - g_lo)).clamp(0.15, 0.85)
                    } else {
                        0.5
                    }
                } else {
                    0.5
                };
                let diff = hi_c - lo_c;
                let trial = if diff.is_finite() {
                    frac * diff + lo_c
                } else {
                    (1.0 - frac) * lo_c + frac * hi_c
                };
                let warm = predict_warm(lo_c, &lo_params, trial);
                if let Some((d, solved_p)) = eval_at_c(&warm, trial) {
                    if d >= delta_target {
                        hi_c = trial;
                        hi_d = Some(d);
                        infeasible_wall = false;
                    } else {
                        lo_c = trial;
                        lo_d = d;
                        lo_params = solved_p;
                    }
                } else {
                    hi_c = trial;
                    hi_d = None;
                    infeasible_wall = true;
                }
            }
            if ever_hit_ceiling && hi_d.is_none() {
                return Err(FitError::NonFiniteEvaluation);
            }
            let (bound, at_bound) = if infeasible_wall && hi_d.is_none() {
                (lo_c, true)
            } else {
                (0.5_f64 * lo_c + 0.5 * hi_c, false)
            };
            if !bound.is_finite() {
                return Err(FitError::NonFiniteEvaluation);
            }
            Ok((bound, at_bound))
        };

        let (lower, lower_at_bound) = find_dir(-1.0)?;
        let (upper, upper_at_bound) = find_dir(1.0)?;
        if !best.is_finite() || !lower.is_finite() || !upper.is_finite() {
            return Err(FitError::NonFiniteEvaluation);
        }

        Ok(ProfileInterval {
            param: label.to_owned(),
            best,
            lower,
            upper,
            sigma_level,
            confidence,
            critical_delta: delta_target,
            lower_at_bound,
            upper_at_bound,
        })
    }

    /// Convert a component [`DerivedId`](crate::params::DerivedId) (e.g. `voigt.fwhm()`,
    /// `bortel.fwhm()`, `hill.ec50()`, `hypermet.fwhm()`) into a differentiable [`Tie`]
    /// backed by the component's analytical `DerivedSpec`, suitable for
    /// [`FitReport::profile_derived_interval`], [`FitReport::eval_derived`], and
    /// [`McmcChain::eval_derived`](crate::mcmc::McmcChain::eval_derived).
    pub fn derived_tie(&self, key: impl ParamKey) -> Result<Tie> {
        self.compiled.derived_tie(key)
    }

    /// Compute the exact asymmetric 1D profile-likelihood / profile-$\chi^2$ confidence
    /// interval for a built-in component [`DerivedId`](crate::params::DerivedId)
    /// (such as `voigt.fwhm()`, `bortel.fwhm()`, `hill.ec50()`, or `hypermet.fwhm()`,
    /// including components inside [`Model::convolve`](crate::expr::Model::convolve),
    /// [`Model::integrate_bins`](crate::expr::Model::integrate_bins), or
    /// [`Model::warp_x`](crate::expr::Model::warp_x)).
    pub fn profile_derived_spec_interval(
        &self,
        key: impl ParamKey,
        x: &[X],
        y: &[f64],
        options: &ProfileOptions,
    ) -> Result<ProfileInterval> {
        let name = key.as_param_name();
        let tie = self.derived_tie(name)?;
        self.profile_derived_interval(name, &tie, x, y, options)
    }

    /// Compute the exact 2D joint Wald covariance confidence ellipse boundary
    /// (`n_points` vertices) for `(key_x, key_y)` at coverage `confidence` $\in (0, 1)$.
    ///
    /// Uses the 2-parameter finite-sample $2 F_{2, \text{dof}}(\text{confidence})$ radius
    /// when residual variance was estimated (`scale_covar == true`), and
    /// $\chi^2_2(\text{confidence})$ when observation variances are known or under `PoissonCash`.
    pub fn covariance_contour(
        &self,
        key_x: impl ParamKey,
        key_y: impl ParamKey,
        confidence: f64,
        n_points: usize,
    ) -> Result<ConfidenceContour2D> {
        Self::validate_confidence(confidence)?;
        if n_points < 3 {
            return Err(FitError::InvalidConfig(
                "covariance_contour requires n_points >= 3",
            ));
        }
        let name_x = key_x.as_param_name();
        let name_y = key_y.as_param_name();
        let ix = self
            .compiled
            .mapping
            .index_of(name_x)
            .ok_or_else(|| FitError::UnknownParameter(name_x.to_owned()))?;
        let iy = self
            .compiled
            .mapping
            .index_of(name_y)
            .ok_or_else(|| FitError::UnknownParameter(name_y.to_owned()))?;
        if ix == iy {
            return Err(FitError::InvalidConfig(
                "covariance_contour requires two distinct parameters",
            ));
        }

        let center_x = self.value(name_x)?;
        let center_y = self.value(name_y)?;
        let v_xx = self.covariance[(ix, ix)];
        let v_yy = self.covariance[(iy, iy)];
        let v_xy = 0.5 * (self.covariance[(ix, iy)] + self.covariance[(iy, ix)]);
        #[allow(clippy::suspicious_operation_groupings)]
        let det = v_xx * v_yy - v_xy * v_xy;
        if !det.is_finite() || v_xx <= 0.0 || v_yy <= 0.0 || det <= 0.0 {
            return Err(FitError::SingularCovariance);
        }

        let p_clamped = confidence.clamp(1e-15, 1.0 - 1e-15);
        let critical_sq = if self.uses_student_t() {
            if self.dof == 0 {
                return Err(FitError::InvalidConfig(
                    "2D F-distribution confidence contour requires dof > 0",
                ));
            }
            let f_dist = FisherSnedecor::new(2.0, self.dof as f64).map_err(|_| {
                FitError::InvalidConfig("invalid F-distribution degrees of freedom")
            })?;
            2.0 * f_dist.inverse_cdf(p_clamped)
        } else {
            let chi2 = ChiSquared::new(2.0)
                .map_err(|_| FitError::InvalidConfig("failed to construct ChiSquared(2)"))?;
            chi2.inverse_cdf(p_clamped)
        };
        if !critical_sq.is_finite() {
            return Err(FitError::InvalidConfig(
                "covariance_contour critical quantile overflowed to non-finite",
            ));
        }

        let half_trace = 0.5 * (v_xx + v_yy);
        let half_diff = 0.5 * (v_xx - v_yy);
        let disc = half_diff.hypot(v_xy);
        let lam1 = (half_trace + disc).max(0.0);
        let lam2 = (half_trace - disc).max(0.0);
        let psi = 0.5 * (2.0 * v_xy).atan2(v_xx - v_yy);
        let (sin_p, cos_p) = psi.sin_cos();
        let a = (critical_sq * lam1).sqrt();
        let b = (critical_sq * lam2).sqrt();

        let mut points = Vec::with_capacity(n_points);
        let n_f = n_points as f64;
        for idx in 0..n_points {
            let angle = std::f64::consts::TAU * (idx as f64) / n_f;
            let (sin_t, cos_t) = angle.sin_cos();
            let u = a * cos_t;
            let w = b * sin_t;
            let px = cos_p * u + -(sin_p * w) + center_x;
            let py = sin_p * u + cos_p * w + center_y;
            points.push((px, py));
        }

        Ok(ConfidenceContour2D {
            param_x: name_x.to_owned(),
            param_y: name_y.to_owned(),
            center_x,
            center_y,
            confidence,
            critical_sq,
            points,
        })
    }

    /// Evaluate the true nonlinear 2D profile-$\chi^2$ / profile-deviance surface
    /// across `grid_x` $\times$ `grid_y`.
    ///
    /// Re-optimizes all remaining free parameters at every grid point and computes
    /// the exact 2-parameter $\chi^2(2)$ or $2 s^2 F(2, \text{dof})$ contour threshold.
    #[expect(
        clippy::too_many_arguments,
        reason = "2D profile scan naturally requires parameter pair, dataset, coordinate axes, and options"
    )]
    pub fn profile_contour_grid(
        &self,
        key_x: impl ParamKey,
        key_y: impl ParamKey,
        x: &[X],
        y: &[f64],
        grid_x: &[f64],
        grid_y: &[f64],
        options: &ProfileOptions,
    ) -> Result<ProfileContourGrid2D> {
        let eff_loss = options.effective_loss(self.loss);
        let eff_obj = options.effective_objective(&self.objective);
        eff_loss.validate()?;
        eff_obj.validate(y.len())?;
        if grid_x.is_empty() || grid_y.is_empty() {
            return Err(FitError::InvalidConfig(
                "profile_contour_grid requires non-empty grid_x and grid_y",
            ));
        }
        if grid_x.iter().any(|v| !v.is_finite()) || grid_y.iter().any(|v| !v.is_finite()) {
            return Err(FitError::InvalidConfig(
                "profile_contour_grid coordinates must be finite",
            ));
        }

        let name_x = key_x.as_param_name();
        let name_y = key_y.as_param_name();
        let ix = self
            .compiled
            .mapping
            .index_of(name_x)
            .ok_or_else(|| FitError::UnknownParameter(name_x.to_owned()))?;
        let iy = self
            .compiled
            .mapping
            .index_of(name_y)
            .ok_or_else(|| FitError::UnknownParameter(name_y.to_owned()))?;
        if ix == iy {
            return Err(FitError::InvalidConfig(
                "profile_contour_grid requires two distinct parameters",
            ));
        }
        if !matches!(self.compiled.mapping.roles[ix], ParamRole::Free { .. })
            || !matches!(self.compiled.mapping.roles[iy], ParamRole::Free { .. })
        {
            return Err(FitError::InvalidConfig(
                "profile_contour_grid requires free (unfixed, untied) target parameters",
            ));
        }

        let (confidence, _, critical_delta, _) = resolve_profile_threshold(
            self.dof,
            self.reduced_chisq,
            self.scale_covar,
            eff_obj,
            options,
            2,
        )?;

        let px_meta = self
            .params
            .get(name_x)
            .ok_or_else(|| FitError::UnknownParameter(name_x.to_owned()))?;
        let py_meta = self
            .params
            .get(name_y)
            .ok_or_else(|| FitError::UnknownParameter(name_y.to_owned()))?;

        let eval_cell = |gx: f64, gy: f64| -> f64 {
            if gx < px_meta.min || gx > px_meta.max || gy < py_meta.min || gy > py_meta.max {
                return f64::INFINITY;
            }
            self.eval_fixed_profile_delta(&[(name_x, gx), (name_y, gy)], x, y, options)
                .unwrap_or(f64::INFINITY)
        };

        #[cfg(feature = "parallel")]
        let delta_stat: Vec<Vec<f64>> = {
            use rayon::prelude::*;
            let nx = grid_x.len();
            let coords: Vec<(f64, f64)> = grid_y
                .iter()
                .flat_map(|&gy| grid_x.iter().map(move |&gx| (gx, gy)))
                .collect();
            let flat: Vec<f64> = coords
                .into_par_iter()
                .map(|(gx, gy)| eval_cell(gx, gy))
                .collect();
            flat.chunks(nx).map(<[f64]>::to_vec).collect()
        };

        #[cfg(not(feature = "parallel"))]
        let delta_stat: Vec<Vec<f64>> = grid_y
            .iter()
            .map(|&gy| grid_x.iter().map(|&gx| eval_cell(gx, gy)).collect())
            .collect();

        Ok(ProfileContourGrid2D {
            param_x: name_x.to_owned(),
            param_y: name_y.to_owned(),
            grid_x: grid_x.to_vec(),
            grid_y: grid_y.to_vec(),
            delta_stat,
            critical_delta,
            confidence,
        })
    }
}

/// Nudge any free (unfixed, untied) parameter sitting on an exact finite bound by a tiny
/// relative interior margin so smooth latent-bijection warm starts retain non-zero gradient.
pub(crate) fn nudge_exact_bound_free_params(params: &mut crate::params::Parameters) {
    let names = params.names();
    for name in names {
        let Ok(p) = params.get_mut(name.as_str()) else {
            continue;
        };
        if !p.vary || p.tie.is_some() {
            continue;
        }
        match (p.min.is_finite(), p.max.is_finite()) {
            (true, true) if p.max > p.min => {
                let span = p.max - p.min;
                let eps = 1e-7 * span;
                if p.value <= 1e-13f64 * span + p.min {
                    p.value = (p.min + eps).min(0.5 * (p.min + p.max));
                } else if p.value >= 1e-13f64 * -span + p.max {
                    p.value = (p.max - eps).max(0.5 * (p.min + p.max));
                }
            }
            (true, false) => {
                let s = p.min.abs().max(1.0);
                let eps = 1e-7 * s;
                if p.value <= 1e-13f64 * s + p.min {
                    p.value = p.min + eps;
                }
            }
            (false, true) => {
                let s = p.max.abs().max(1.0);
                let eps = 1e-7 * s;
                if p.value >= 1e-13f64 * -s + p.max {
                    p.value = p.max - eps;
                }
            }
            _ => {}
        }
    }
}

fn eval_tie_value(expr: &Tie, params: &Parameters) -> Result<f64> {
    let v = match expr {
        Tie::Alias(target) => params.value(target.as_str())?,
        Tie::Scale { target, factor } => factor * params.value(target.as_str())?,
        Tie::Affine {
            target,
            scale,
            offset,
        } => scale * params.value(target.as_str())? + *offset,
        Tie::LinearComb { terms, offset } => {
            let mut acc = *offset;
            for (name, coeff) in terms {
                acc += coeff * params.value(name.as_str())?;
            }
            acc
        }
        Tie::Expr(nl) => {
            let mut vals = Vec::with_capacity(nl.inputs.len());
            for name in &nl.inputs {
                vals.push(params.value(name.as_str())?);
            }
            nl.kernel.eval_f64(&vals)
        }
    };
    if v.is_finite() {
        Ok(v)
    } else {
        Err(FitError::NonFiniteEvaluation)
    }
}

fn eval_tie_value_and_grad(
    expr: &Tie,
    params: &Parameters,
    param_names: &[String],
) -> Result<(f64, Vec<f64>)> {
    let idx_of = |name: &str| -> Result<usize> {
        param_names
            .iter()
            .position(|n| n == name)
            .ok_or_else(|| FitError::UnknownParameter(name.to_owned()))
    };
    let n_total = param_names.len();
    let mut grad = vec![0.0_f64; n_total];
    let val = match expr {
        Tie::Alias(target) => {
            let idx = idx_of(target)?;
            grad[idx] = 1.0;
            params.value(target.as_str())?
        }
        Tie::Scale { target, factor } => {
            let idx = idx_of(target)?;
            grad[idx] = *factor;
            factor * params.value(target.as_str())?
        }
        Tie::Affine {
            target,
            scale,
            offset,
        } => {
            let idx = idx_of(target)?;
            grad[idx] = *scale;
            scale * params.value(target.as_str())? + *offset
        }
        Tie::LinearComb { terms, offset } => {
            let mut v = *offset;
            for (name, coeff) in terms {
                let idx = idx_of(name)?;
                grad[idx] += coeff;
                v += coeff * params.value(name.as_str())?;
            }
            v
        }
        Tie::Expr(nl) => {
            let k = nl.inputs.len();
            let mut indices = Vec::with_capacity(k);
            let mut vals = Vec::with_capacity(k);
            for name in &nl.inputs {
                indices.push(idx_of(name)?);
                vals.push(params.value(name.as_str())?);
            }
            let v = nl.kernel.eval_f64(&vals);
            if !v.is_finite() {
                return Err(FitError::NonFiniteEvaluation);
            }
            let mut dual_in: Vec<Dual> = vals.iter().map(|&u| Dual::constant(u)).collect();
            for j in 0..k {
                dual_in[j] = Dual::variable(vals[j]);
                let out = nl.kernel.eval_dual(&dual_in);
                if !out.eps.is_finite() {
                    return Err(FitError::NonFiniteEvaluation);
                }
                grad[indices[j]] += out.eps;
                dual_in[j] = Dual::constant(vals[j]);
            }
            v
        }
    };
    if !val.is_finite() {
        return Err(FitError::NonFiniteEvaluation);
    }
    Ok((val, grad))
}

#[derive(Debug)]
struct ScaledLinearEqKernel {
    coeffs: Vec<f64>,
    shift: f64,
    inv_scale: f64,
}

impl ScalarTieKernel for ScaledLinearEqKernel {
    fn eval_f64(&self, args: &[f64]) -> f64 {
        let mut acc = self.shift;
        for (&a, &c) in args.iter().zip(self.coeffs.iter()) {
            acc += c * a;
        }
        acc * self.inv_scale
    }

    fn eval_dual(&self, args: &[Dual]) -> Dual {
        let mut acc = Dual::constant(self.shift);
        for (&a, &c) in args.iter().zip(self.coeffs.iter()) {
            acc += a * Dual::constant(c);
        }
        acc * Dual::constant(self.inv_scale)
    }

    fn eval_jet2(&self, args: &[Jet2]) -> Jet2 {
        let mut acc = Jet2::constant(self.shift);
        for (&a, &c) in args.iter().zip(self.coeffs.iter()) {
            acc += a * Jet2::constant(c);
        }
        acc * Jet2::constant(self.inv_scale)
    }
}

#[derive(Debug)]
struct ScaledExprEqKernel {
    inner: NonlinearTie,
    target: f64,
    inv_scale: f64,
}

impl ScalarTieKernel for ScaledExprEqKernel {
    fn eval_f64(&self, args: &[f64]) -> f64 {
        (self.inner.kernel.eval_f64(args) - self.target) * self.inv_scale
    }

    fn eval_dual(&self, args: &[Dual]) -> Dual {
        (self.inner.kernel.eval_dual(args) - Dual::constant(self.target))
            * Dual::constant(self.inv_scale)
    }

    fn eval_jet2(&self, args: &[Jet2]) -> Jet2 {
        (self.inner.kernel.eval_jet2(args) - Jet2::constant(self.target))
            * Jet2::constant(self.inv_scale)
    }
}

fn build_scaled_tie_eq_constraint(expr: &Tie, target_val: f64, inv_scale: f64) -> Constraint {
    match expr {
        Tie::Alias(target) => Constraint::eq(
            vec![target.clone()],
            ScaledLinearEqKernel {
                coeffs: vec![1.0],
                shift: -target_val,
                inv_scale,
            },
        ),
        Tie::Scale { target, factor } => Constraint::eq(
            vec![target.clone()],
            ScaledLinearEqKernel {
                coeffs: vec![*factor],
                shift: -target_val,
                inv_scale,
            },
        ),
        Tie::Affine {
            target,
            scale,
            offset,
        } => Constraint::eq(
            vec![target.clone()],
            ScaledLinearEqKernel {
                coeffs: vec![*scale],
                shift: offset - target_val,
                inv_scale,
            },
        ),
        Tie::LinearComb { terms, offset } => Constraint::eq(
            terms
                .iter()
                .map(|(n, _)| n.clone())
                .collect::<Vec<String>>(),
            ScaledLinearEqKernel {
                coeffs: terms.iter().map(|(_, c)| *c).collect(),
                shift: offset - target_val,
                inv_scale,
            },
        ),
        Tie::Expr(nl) => Constraint::eq(
            nl.inputs.clone(),
            ScaledExprEqKernel {
                inner: nl.clone(),
                target: target_val,
                inv_scale,
            },
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_options_rejects_extreme_overflowing_thresholds() {
        let huge_sigma = ProfileOptions::default().with_sigma_level(1e200);
        assert!(matches!(
            resolve_profile_threshold(4, Some(1.0), true, &Objective::LeastSquares, &huge_sigma, 1),
            Err(FitError::InvalidConfig(_))
        ));

        let huge_joint = ProfileOptions::default().with_joint_params(usize::MAX);
        assert!(matches!(
            resolve_profile_threshold(4, Some(1.0), true, &Objective::LeastSquares, &huge_joint, 1),
            Err(FitError::InvalidConfig(_))
        ));
    }

    #[test]
    fn unbounded_extreme_scale_profile_intervals_never_leak_infinity() {
        use crate::expr::Model;
        use crate::models::Constant;

        let cst = Constant::new("c_");
        let p_c0 = cst.c0();
        let model = Model::leaf(cst);
        let x = [0.0_f64, 1.0, 2.0];

        // 1. Finite interval near 1.2e308 where `lo + hi > f64::MAX`: both profile methods must
        // converge to finite lower/upper bounds rather than overflowing `0.5 * (lo + hi)` to +Inf.
        let y_near_max = [1.2e308_f64, 1.2e308, 1.2e308];
        let mut params = model.make_params().unwrap();
        params.set(&p_c0, 1.2e308).unwrap();
        let w_mid = Weights::Sigma(vec![1e153; 3]);
        let rep_mid = model
            .fit(&params, &x, &y_near_max)
            .weights(w_mid.clone())
            .run()
            .unwrap();
        let opts_mid = ProfileOptions::default().with_weights(w_mid);

        let ci = rep_mid
            .profile_confidence_interval(&p_c0, &x, &y_near_max, &opts_mid)
            .expect("1.2e308 finite profile CI should succeed without midpoint overflow");
        assert!(
            ci.best.is_finite() && ci.lower.is_finite() && ci.upper.is_finite(),
            "non-finite profile_confidence_interval: {ci:?}"
        );

        let ci_der = rep_mid
            .profile_derived_interval("c0", &Tie::alias(&p_c0), &x, &y_near_max, &opts_mid)
            .expect("1.2e308 finite derived profile CI should succeed without midpoint overflow");
        assert!(
            ci_der.best.is_finite() && ci_der.lower.is_finite() && ci_der.upper.is_finite(),
            "non-finite profile_derived_interval: {ci_der:?}"
        );

        // 2. Unbracketable upper bound exceeding `f64::MAX` on an unbounded parameter:
        // outward step overflows `f64::MAX` without reaching `critical_delta`, so both methods
        // must return `Err(FitError::NonFiniteEvaluation)` rather than `Ok` with `±Inf`.
        let y_edge = [1.79e308_f64, 1.79e308, 1.79e308];
        let mut p_edge = model.make_params().unwrap();
        p_edge.set(&p_c0, 1.79e308).unwrap();
        let rep_edge = model
            .fit(&p_edge, &x, &y_edge)
            .weights(Weights::Sigma(vec![1e153; 3]))
            .run()
            .unwrap();
        let opts_huge_w = ProfileOptions::default().with_weights(Weights::Sigma(vec![1e308; 3]));
        assert!(
            matches!(
                rep_edge.profile_confidence_interval(&p_c0, &x, &y_edge, &opts_huge_w),
                Err(FitError::NonFiniteEvaluation)
            ),
            "expected NonFiniteEvaluation when unbounded profile upper bound exceeds f64::MAX"
        );
        let opts_huge_sigma = ProfileOptions::default()
            .with_weights(Weights::Sigma(vec![1e153; 3]))
            .with_sigma_level(1e154);
        assert!(
            matches!(
                rep_edge.profile_derived_interval(
                    "c0",
                    &Tie::alias(&p_c0),
                    &x,
                    &y_edge,
                    &opts_huge_sigma
                ),
                Err(FitError::NonFiniteEvaluation)
            ),
            "expected NonFiniteEvaluation when derived profile upper bound exceeds f64::MAX"
        );
    }

    #[test]
    fn test_covariance_contour_extreme_confidence_no_panic() {
        use crate::Model;
        use crate::models::Linear;

        let lin = Linear::new("l_");
        let model = Model::leaf(lin.clone());
        let params = model.make_params().expect("make_params");
        let x = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        let y = [1.1, 2.9, 5.2, 6.8, 9.1, 10.9];
        let rep = model.fit(&params, &x, &y).run().expect("fit");

        for conf in [1.0 - f64::EPSILON, f64::MIN_POSITIVE, 5e-324] {
            let contour = rep
                .covariance_contour(lin.slope(), lin.intercept(), conf, 8)
                .expect("clamped extreme confidence contour should succeed without statrs panic");
            assert!(contour.critical_sq.is_finite() && contour.critical_sq >= 0.0);
            assert!(
                contour
                    .points
                    .iter()
                    .all(|&(px, py)| px.is_finite() && py.is_finite())
            );
        }
    }
}
