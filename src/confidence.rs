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

use crate::error::{FitError, Result};
use crate::objective::{Loss, Objective, Weights};
use crate::params::{ParamKey, ParamRole};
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
    if options.joint_params == 0 {
        return Err(FitError::InvalidConfig(
            "ProfileOptions::joint_params must be >= 1",
        ));
    }
    let k = options.joint_params.max(min_joint_params);
    let (confidence, eq_sigma) = if let Some(c) = options.confidence {
        FitReport::<f64>::validate_confidence(c)?;
        let norm = Normal::new(0.0, 1.0)
            .map_err(|_| FitError::InvalidConfig("failed to construct standard normal"))?;
        let eq_s = norm.inverse_cdf(0.5f64.mul_add(c, 0.5));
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
        Ok((confidence, eq_sigma, unscaled * s2, unscaled.sqrt()))
    }
}

impl<X: Copy + Send + Sync + 'static> FitReport<X> {
    fn eval_fixed_profile_delta(
        &self,
        fixed_pairs: &[(&str, f64)],
        x: &[X],
        y: &[f64],
        options: &ProfileOptions,
    ) -> Option<f64> {
        let eff_loss = options.effective_loss(self.loss);
        let eff_obj = options.effective_objective(&self.objective);
        let mut p_fixed = self.params.clone();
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
            return Some(2.0f64.mul_add(c_data + c_prior, -self.objective_cost).max(0.0));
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
        Some((rep.objective_cost - self.objective_cost).max(0.0))
    }

    /// Compute an asymmetric 1D profile confidence interval for `key`.
    ///
    /// Re-optimizes all other free parameters at each trial value of `key`
    /// until the profile statistic increases by the exact critical threshold $\Delta S$:
    /// - `Objective::PoissonCash` or known-variance WLS: $\Delta S = \chi^2_k(p)$ (Wilks' theorem).
    /// - Scaled unweighted OLS (`scale_covar = true`): $\Delta \chi^2 = k \cdot F_{k, \text{dof}}(p) \cdot s^2$.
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

        let stderr = self.stderr(name)?.max(1e-5 * best.abs().max(1.0));

        let find_bound = |dir: f64, limit: f64| -> (f64, bool) {
            let mut lo_v = best;
            let mut step = stderr * step_mult;
            let mut hi_v = best;
            let mut bracketed = false;

            for _ in 0..16 {
                let mut cand = dir.mul_add(step, best);
                let hit_limit = if (dir > 0.0 && cand >= limit) || (dir < 0.0 && cand <= limit) {
                    cand = limit;
                    true
                } else {
                    false
                };

                if let Some(d) = self.eval_fixed_profile_delta(&[(name, cand)], x, y, options) {
                    if d >= delta_target {
                        hi_v = cand;
                        bracketed = true;
                        break;
                    }
                    lo_v = cand;
                } else {
                    hi_v = cand;
                    bracketed = true;
                    break;
                }
                if hit_limit {
                    return (limit, true);
                }
                step *= 2.0;
            }

            if !bracketed {
                return (lo_v, false);
            }

            let tol = 1e-5 * stderr;
            for _ in 0..28 {
                if (hi_v - lo_v).abs() <= tol {
                    break;
                }
                let mid = 0.5 * (lo_v + hi_v);
                if let Some(d) = self.eval_fixed_profile_delta(&[(name, mid)], x, y, options) {
                    if d >= delta_target {
                        hi_v = mid;
                    } else {
                        lo_v = mid;
                    }
                } else {
                    hi_v = mid;
                }
            }
            (0.5 * (lo_v + hi_v), false)
        };

        let (lower, lower_at_bound) = find_bound(-1.0, min_b);
        let (upper, upper_at_bound) = find_bound(1.0, max_b);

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
        let det = v_xx.mul_add(v_yy, -(v_xy * v_xy));
        if !det.is_finite() || v_xx <= 0.0 || v_yy <= 0.0 || det <= 0.0 {
            return Err(FitError::SingularCovariance);
        }

        let critical_sq = if self.uses_student_t() {
            if self.dof == 0 {
                return Err(FitError::InvalidConfig(
                    "2D F-distribution confidence contour requires dof > 0",
                ));
            }
            let f_dist = FisherSnedecor::new(2.0, self.dof as f64).map_err(|_| {
                FitError::InvalidConfig("invalid F-distribution degrees of freedom")
            })?;
            2.0 * f_dist.inverse_cdf(confidence)
        } else {
            let chi2 = ChiSquared::new(2.0)
                .map_err(|_| FitError::InvalidConfig("failed to construct ChiSquared(2)"))?;
            chi2.inverse_cdf(confidence)
        };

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
            let px = cos_p.mul_add(u, -(sin_p * w)) + center_x;
            let py = sin_p.mul_add(u, cos_p * w) + center_y;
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
                if p.value <= 1e-13f64.mul_add(span, p.min) {
                    p.value = (p.min + eps).min(0.5 * (p.min + p.max));
                } else if p.value >= 1e-13f64.mul_add(-span, p.max) {
                    p.value = (p.max - eps).max(0.5 * (p.min + p.max));
                }
            }
            (true, false) => {
                let s = p.min.abs().max(1.0);
                let eps = 1e-7 * s;
                if p.value <= 1e-13f64.mul_add(s, p.min) {
                    p.value = p.min + eps;
                }
            }
            (false, true) => {
                let s = p.max.abs().max(1.0);
                let eps = 1e-7 * s;
                if p.value >= 1e-13f64.mul_add(-s, p.max) {
                    p.value = p.max - eps;
                }
            }
            _ => {}
        }
    }
}
