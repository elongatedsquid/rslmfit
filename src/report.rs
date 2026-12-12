//! Rich [`FitReport<X>`] containing converged parameters, covariances,
//! delta-method derived quantities, goodness-of-fit statistics, and curve evaluators.

use std::collections::BTreeMap;

use nalgebra::DMatrix;
#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};
use statrs::distribution::{ChiSquared, ContinuousCDF, FisherSnedecor, Normal, StudentsT};

use crate::error::{FitError, Result};
use crate::objective::{Objective, Weights};
use crate::params::{ParamKey, Parameters};
use crate::tape::{CompiledModel, EvalScratch};

/// Reason the optimizer stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum TerminationReason {
    /// Relative cost change fell below `ftol`.
    CostTolerance,
    /// Relative parameter step fell below `xtol`.
    StepTolerance,
    /// Infinity-norm of the scaled gradient fell below `gtol`.
    GradientTolerance,
    /// Damping grew beyond the maximum without finding a descent step.
    Stagnated,
    /// Reached `max_iter`.
    MaxIterations,
}

impl TerminationReason {
    /// Return `true` if the optimizer met a convergence tolerance (`CostTolerance`,
    /// `StepTolerance`, or `GradientTolerance`).
    #[inline]
    pub const fn is_converged(self) -> bool {
        matches!(
            self,
            Self::CostTolerance | Self::StepTolerance | Self::GradientTolerance
        )
    }
}

/// Value and delta-method $1\sigma$ standard error of a derived component quantity
/// (e.g. `p1_fwhm`, `p1_area`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct DerivedValue {
    /// Best-fit value of the derived quantity.
    pub value: f64,
    /// Delta-method $1\sigma$ standard error $\sqrt{\nabla g^T \Sigma \nabla g}$.
    pub stderr: f64,
}

/// Outcome of a nested-model $F$-test comparing a full model against a restricted model.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct FTestResult {
    /// $F$-statistic comparing the reduction in sum of squares per extra parameter.
    pub f_stat: f64,
    /// Upper-tail $p$-value $P(F_{\text{df\_num}, \text{df\_den}} \ge f_{\text{stat}})$.
    pub p_value: f64,
    /// Numerator degrees of freedom (extra free parameters in the full model).
    pub df_num: usize,
    /// Denominator degrees of freedom (residual degrees of freedom of the full model).
    pub df_den: usize,
}

/// Outcome of a nested-model likelihood-ratio ($\Delta C$ or $\Delta\chi^2$) test
/// comparing a full model against a restricted model via Wilks' theorem.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct LrtResult {
    /// Deviance / $\chi^2$ reduction $\Delta S = \max(0, S_{\text{restricted}} - S_{\text{full}})$.
    pub delta_stat: f64,
    /// Upper-tail $p$-value $P(\chi^2_{\text{df}} \ge \Delta S)$.
    pub p_value: f64,
    /// Degrees of freedom (extra free parameters in the full model).
    pub df: usize,
}

/// Serializable, model-independent snapshot of a [`FitReport`].
///
/// Returned by [`FitReport::summary`] for logging, JSON/TOML export, or archiving
/// without carrying the compiled expression tape.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct FitSummary {
    /// Fitted parameter table (values, bounds, fixed flags, and serializable ties).
    pub params: Parameters,
    /// Ordered parameter names corresponding to rows/columns of `covariance` and `correlation`.
    pub param_names: Vec<String>,
    /// Marginal $1\sigma$ parameter standard errors keyed by parameter name.
    pub uncertainties: BTreeMap<String, f64>,
    /// Derived component quantities (e.g. `fwhm`, `area`) with delta-method standard errors.
    pub derived: BTreeMap<String, DerivedValue>,
    /// Physical parameter covariance matrix $\Sigma_\theta$ (ordered by `param_names`).
    pub covariance: DMatrix<f64>,
    /// Physical parameter correlation matrix (ordered by `param_names`).
    pub correlation: DMatrix<f64>,
    /// Condition number $\kappa$ of the scaled normal matrix.
    pub condition_number: f64,
    /// Unweighted residual sum of squares over active data points.
    pub rss: f64,
    /// Weighted $\chi^2$ or Poisson Cash deviance $C$.
    pub chisq: f64,
    /// Reduced $\chi^2_\nu = \chi^2 / \text{dof}$, or `None` when `dof == 0`.
    pub reduced_chisq: Option<f64>,
    /// Active (non-masked) data point count.
    pub n_data: usize,
    /// Residual degrees of freedom.
    pub dof: usize,
    /// Upper-tail goodness-of-fit $p$-value, when variances are known or under `PoissonCash`.
    pub p_value: Option<f64>,
    /// Coefficient of determination $R^2$.
    pub r_squared: f64,
    /// Adjusted $R^2_{\text{adj}}$, or `None` when `dof == 0`.
    pub adj_r_squared: Option<f64>,
    /// Akaike Information Criterion ($\text{AIC}$).
    pub aic: f64,
    /// Small-sample corrected $\text{AICc}$, or `None` when $N \le p + 1$.
    pub aicc: Option<f64>,
    /// Bayesian Information Criterion ($\text{BIC}$).
    pub bic: f64,
    /// Number of outer solver iterations performed.
    pub niter: usize,
    /// Total number of objective evaluations performed.
    pub nfev: usize,
    /// Total number of Jacobian evaluations performed.
    pub njev: usize,
    /// Reason the optimizer terminated.
    pub termination: TerminationReason,
    /// Names of free parameters pinned against a box bound.
    pub at_boundary: Vec<String>,
}

/// Complete outcome of a model fit.
#[derive(Debug, Clone)]
pub struct FitReport<X = f64>
where
    X: Copy + Send + Sync + 'static,
{
    pub(crate) compiled: CompiledModel<X>,
    pub(crate) phi: Vec<f64>,
    pub(crate) cov_phi: DMatrix<f64>,
    pub(crate) scale_covar: bool,
    pub(crate) objective: Objective,
    pub(crate) n_active: usize,
    pub(crate) objective_cost: f64,
    /// Fitted [`Parameters`] containing final values, bounds, and tie definitions.
    pub params: Parameters,
    /// Ordered parameter names corresponding to rows/columns of `covariance` and `correlation`.
    pub param_names: Vec<String>,
    /// Marginal $1\sigma$ parameter standard errors keyed by parameter name.
    pub uncertainties: BTreeMap<String, f64>,
    /// Derived component quantities (e.g. `fwhm`, `area`) with delta-method standard errors.
    pub derived: BTreeMap<String, DerivedValue>,
    /// Physical parameter covariance matrix $\Sigma_\theta$ (ordered by `param_names`).
    pub covariance: DMatrix<f64>,
    /// Physical parameter correlation matrix (ordered by `param_names`).
    pub correlation: DMatrix<f64>,
    /// Condition number $\kappa$ of the scaled normal matrix (higher indicates collinearity).
    pub condition_number: f64,
    /// Unweighted residual sum of squares $\sum_i (y_i - f_i)^2$.
    pub rss: f64,
    /// Weighted $\chi^2 = \sum_i w_i (y_i - f_i)^2$ (or Poisson Cash deviance $C$).
    pub chisq: f64,
    /// Reduced $\chi^2_\nu = \chi^2 / \text{dof}$, or `None` when `dof == 0`.
    pub reduced_chisq: Option<f64>,
    /// Residual degrees of freedom $\max(0, N - p_{\text{free}})$.
    pub dof: usize,
    /// Upper-tail goodness-of-fit survival probability $P(\chi^2_{\text{dof}} \ge \chi^2_{\text{obs}})$
    /// when `dof > 0` and observation variances are known (`scale_covar == false` or `Objective::PoissonCash`).
    /// `None` for unweighted / variance-scaled OLS where residual variance is estimated from the data.
    pub p_value: Option<f64>,
    /// Coefficient of determination $R^2 = 1 - \text{RSS}/\text{TSS}$.
    pub r_squared: f64,
    /// Adjusted $R^2_{\text{adj}}$, or `None` when `dof == 0`.
    pub adj_r_squared: Option<f64>,
    /// Akaike Information Criterion ($\text{AIC}$).
    pub aic: f64,
    /// Small-sample corrected Akaike Information Criterion ($\text{AICc}$), or `None` if $N \le p + 1$.
    pub aicc: Option<f64>,
    /// Bayesian Information Criterion ($\text{BIC}$).
    pub bic: f64,
    /// Number of outer solver iterations performed.
    pub niter: usize,
    /// Total number of objective/model evaluations performed.
    pub nfev: usize,
    /// Total number of Jacobian evaluations performed.
    pub njev: usize,
    /// Reason the optimizer terminated.
    pub termination: TerminationReason,
    /// Names of free parameters that converged on (or numerically adjacent to) a box bound.
    pub at_boundary: Vec<String>,
}

impl<X: Copy + Send + Sync + 'static> FitReport<X> {
    /// Return `true` if the solver terminated by meeting a convergence tolerance.
    #[inline]
    pub const fn converged(&self) -> bool {
        self.termination.is_converged()
    }

    /// Number of active (non-masked) data points used in the fit.
    #[inline]
    pub const fn n_data(&self) -> usize {
        self.n_active
    }

    /// Minimized statistical objective value ($2 \cdot \text{cost}$: $\sum \rho(r_i^2)$ for
    /// least squares, or Cash deviance $C$ for [`Objective::PoissonCash`]).
    #[inline]
    pub const fn objective_cost(&self) -> f64 {
        self.objective_cost
    }

    /// Look up the best-fit value of parameter `key`.
    pub fn value(&self, key: impl ParamKey) -> Result<f64> {
        self.params.value(key)
    }

    /// Look up the marginal $1\sigma$ standard error of parameter `key`.
    pub fn stderr(&self, key: impl ParamKey) -> Result<f64> {
        let name = key.as_param_name();
        self.uncertainties
            .get(name)
            .copied()
            .ok_or_else(|| FitError::UnknownParameter(name.to_owned()))
    }

    /// Look up a fitted derived quantity (value + delta-method standard error) by `key`.
    pub fn derived(&self, key: impl ParamKey) -> Result<DerivedValue> {
        let name = key.as_param_name();
        self.derived
            .get(name)
            .copied()
            .ok_or_else(|| FitError::UnknownParameter(name.to_owned()))
    }

    /// Evaluate the total fitted model at `x`.
    pub fn eval(&self, x: &[X]) -> Result<Vec<f64>> {
        let mut scratch = EvalScratch::new(&self.compiled, x.len());
        let vals = self.compiled.eval(&mut scratch, x, &self.phi)?;
        Ok(vals.to_vec())
    }

    /// Evaluate every leaf component individually at `x`, keyed by prefix.
    pub fn eval_components(&self, x: &[X]) -> Result<BTreeMap<String, Vec<f64>>> {
        let mut scratch = EvalScratch::new(&self.compiled, x.len());
        self.compiled.eval_components(&mut scratch, x, &self.phi)
    }

    /// Compute unweighted residuals $r_i = y_i - f(x_i; \hat{\theta})$.
    pub fn residuals(&self, x: &[X], y: &[f64]) -> Result<Vec<f64>> {
        if x.len() != y.len() {
            return Err(FitError::LengthMismatch {
                field: "y",
                expected: x.len(),
                got: y.len(),
            });
        }
        let fitted = self.eval(x)?;
        Ok(y.iter().zip(fitted.iter()).map(|(&yi, &fi)| yi - fi).collect())
    }

    /// Compute weighted residuals $\sqrt{w_i} (y_i - f(x_i; \hat{\theta}))$.
    pub fn weighted_residuals(&self, x: &[X], y: &[f64], weights: &Weights) -> Result<Vec<f64>> {
        let mut res = self.residuals(x, y)?;
        if let Some(sw_vec) = weights.resolve_sqrt_weights(y)? {
            for (ri, &swi) in res.iter_mut().zip(sw_vec.iter()) {
                *ri *= swi;
            }
        }
        Ok(res)
    }

    /// Build a serializable, model-independent [`FitSummary`] snapshot of this report.
    pub fn summary(&self) -> FitSummary {
        FitSummary {
            params: self.params.clone(),
            param_names: self.param_names.clone(),
            uncertainties: self.uncertainties.clone(),
            derived: self.derived.clone(),
            covariance: self.covariance.clone(),
            correlation: self.correlation.clone(),
            condition_number: self.condition_number,
            rss: self.rss,
            chisq: self.chisq,
            reduced_chisq: self.reduced_chisq,
            n_data: self.n_active,
            dof: self.dof,
            p_value: self.p_value,
            r_squared: self.r_squared,
            adj_r_squared: self.adj_r_squared,
            aic: self.aic,
            aicc: self.aicc,
            bic: self.bic,
            niter: self.niter,
            nfev: self.nfev,
            njev: self.njev,
            termination: self.termination,
            at_boundary: self.at_boundary.clone(),
        }
    }

    /// Compute the pointwise `sigma_level`-$\sigma$ prediction uncertainty band
    /// `(lower, upper)` around the fitted curve at `x` via
    /// $\sigma_f(x_i) = \sqrt{(\mathbf{J}_\phi \mathbf{\Sigma}_\phi \mathbf{J}_\phi^T)_{ii}}$.
    pub fn eval_uncertainty_band(
        &self,
        x: &[X],
        sigma_level: f64,
    ) -> Result<(Vec<f64>, Vec<f64>)> {
        if !sigma_level.is_finite() || sigma_level < 0.0 {
            return Err(FitError::InvalidConfig(
                "sigma_level must be finite and non-negative",
            ));
        }
        let m = x.len();
        let n_free = self.compiled.n_free();
        let mut scratch = EvalScratch::new(&self.compiled, m);
        let _ = self
            .compiled
            .eval_and_jacobian(&mut scratch, x, &self.phi)?;
        let vals = &scratch.reg_vals[..m];
        let jac_phi = &scratch.reg_jacs[..m * n_free];

        let mut lower = Vec::with_capacity(m);
        let mut upper = Vec::with_capacity(m);
        for i in 0..m {
            let mut var_i = 0.0_f64;
            for a in 0..n_free {
                let ja = jac_phi[a * m + i];
                let mut sum_b = 0.0;
                for b in 0..n_free {
                    sum_b = self.cov_phi[(a, b)].mul_add(jac_phi[b * m + i], sum_b);
                }
                var_i = ja.mul_add(sum_b, var_i);
            }
            let half = sigma_level * var_i.max(0.0).sqrt();
            lower.push(vals[i] - half);
            upper.push(vals[i] + half);
        }
        Ok((lower, upper))
    }

    #[inline]
    pub(crate) const fn uses_student_t(&self) -> bool {
        self.scale_covar && matches!(self.objective, Objective::LeastSquares)
    }

    pub(crate) fn validate_confidence(confidence: f64) -> Result<()> {
        if !confidence.is_finite() || confidence <= 0.0 || confidence >= 1.0 {
            return Err(FitError::InvalidConfig(
                "confidence level must be finite and strictly in (0, 1)",
            ));
        }
        Ok(())
    }

    fn student_t_critical(dof: usize, confidence: f64) -> Result<f64> {
        Self::validate_confidence(confidence)?;
        if dof == 0 {
            return Err(FitError::InvalidConfig(
                "Student-t interval requires residual degrees of freedom dof > 0",
            ));
        }
        let dist = StudentsT::new(0.0, 1.0, dof as f64)
            .map_err(|_| FitError::InvalidConfig("invalid Student-t degrees of freedom"))?;
        Ok(dist.inverse_cdf(0.5f64.mul_add(confidence, 0.5)))
    }

    fn normal_critical(confidence: f64) -> Result<f64> {
        Self::validate_confidence(confidence)?;
        let dist = Normal::new(0.0, 1.0)
            .map_err(|_| FitError::InvalidConfig("failed to construct standard normal"))?;
        Ok(dist.inverse_cdf(0.5f64.mul_add(confidence, 0.5)))
    }

    fn critical_multiplier(&self, confidence: f64) -> Result<f64> {
        if self.uses_student_t() {
            Self::student_t_critical(self.dof, confidence)
        } else {
            Self::normal_critical(confidence)
        }
    }

    /// Two-sided Wald $p$-value testing $H_0: \theta = 0$ for parameter `key`.
    ///
    /// Uses Student's $t_{\text{dof}}$ distribution when residual variance was estimated
    /// (`scale_covar == true` under `Objective::LeastSquares`) and $\mathcal{N}(0, 1)$
    /// when observation variances are known or under `Objective::PoissonCash`.
    pub fn param_p_value(&self, key: impl ParamKey) -> Result<Option<f64>> {
        self.param_p_value_against(key, 0.0)
    }

    /// Two-sided Wald $p$-value testing $H_0: \theta = \text{null\_value}$ for parameter `key`.
    pub fn param_p_value_against(
        &self,
        key: impl ParamKey,
        null_value: f64,
    ) -> Result<Option<f64>> {
        if !null_value.is_finite() {
            return Err(FitError::InvalidConfig("null_value must be finite"));
        }
        let name = key.as_param_name();
        let val = self.value(name)?;
        let se = self.stderr(name)?;
        let delta = (val - null_value).abs();
        if !se.is_finite() || se <= 0.0 {
            return Ok((delta == 0.0).then_some(1.0));
        }
        let stat = delta / se;
        if self.uses_student_t() {
            if self.dof == 0 {
                return Ok(None);
            }
            let Ok(dist) = StudentsT::new(0.0, 1.0, self.dof as f64) else {
                return Ok(None);
            };
            Ok(Some((2.0 * dist.sf(stat)).clamp(0.0, 1.0)))
        } else {
            let Ok(dist) = Normal::new(0.0, 1.0) else {
                return Ok(None);
            };
            Ok(Some((2.0 * dist.sf(stat)).clamp(0.0, 1.0)))
        }
    }

    /// Symmetric Wald confidence interval `(lower, upper)` at coverage `confidence` $\in (0, 1)$
    /// (e.g. `0.95` for 95%).
    ///
    /// Automatically uses the exact small-sample Student-$t_{\text{dof}}$ quantile when
    /// residual variance was estimated (`scale_covar == true` under `Objective::LeastSquares`),
    /// and the standard Normal quantile when variances are known or under `Objective::PoissonCash`.
    pub fn confidence_interval(
        &self,
        key: impl ParamKey,
        confidence: f64,
    ) -> Result<(f64, f64)> {
        let name = key.as_param_name();
        let val = self.value(name)?;
        let se = self.stderr(name)?;
        let crit = self.critical_multiplier(confidence)?;
        Ok((crit.mul_add(-se, val), crit.mul_add(se, val)))
    }

    /// Explicit small-sample Student-$t_{\text{dof}}$ symmetric confidence interval
    /// `(lower, upper)` at coverage `confidence` $\in (0, 1)$, regardless of `scale_covar`.
    pub fn student_t_interval(&self, key: impl ParamKey, confidence: f64) -> Result<(f64, f64)> {
        let name = key.as_param_name();
        let val = self.value(name)?;
        let se = self.stderr(name)?;
        let crit = Self::student_t_critical(self.dof, confidence)?;
        Ok((crit.mul_add(-se, val), crit.mul_add(se, val)))
    }

    /// Pointwise confidence band `(lower, upper)` around the fitted mean curve at coverage
    /// `confidence` $\in (0, 1)$, using the Student-$t_{\text{dof}}$ or Normal critical multiplier.
    pub fn eval_confidence_band(
        &self,
        x: &[X],
        confidence: f64,
    ) -> Result<(Vec<f64>, Vec<f64>)> {
        let crit = self.critical_multiplier(confidence)?;
        self.eval_uncertainty_band(x, crit)
    }

    /// Pointwise prediction band `(lower, upper)` for a **new observation** at `x`
    /// at coverage `confidence` $\in (0, 1)$:
    /// $f(x_i) \pm t_{\text{crit}} \sqrt{\sigma_f(x_i)^2 + s^2}$, where $s^2 = \chi^2_\nu$
    /// for scaled OLS (`scale_covar == true`) or $1.0$ for known-variance WLS.
    ///
    /// Returns [`FitError::IncompatibleObjective`] for [`Objective::PoissonCash`].
    pub fn eval_prediction_band(
        &self,
        x: &[X],
        confidence: f64,
    ) -> Result<(Vec<f64>, Vec<f64>)> {
        if self.objective != Objective::LeastSquares {
            return Err(FitError::IncompatibleObjective {
                solver: "eval_prediction_band",
                objective: "PoissonCash",
            });
        }
        let crit = self.critical_multiplier(confidence)?;
        let obs_var = if self.scale_covar {
            self.reduced_chisq.ok_or(FitError::InvalidConfig(
                "eval_prediction_band with estimated variance requires dof > 0",
            ))?
        } else {
            1.0
        };
        let m = x.len();
        let n_free = self.compiled.n_free();
        let mut scratch = EvalScratch::new(&self.compiled, m);
        let _ = self
            .compiled
            .eval_and_jacobian(&mut scratch, x, &self.phi)?;
        let vals = &scratch.reg_vals[..m];
        let jac_phi = &scratch.reg_jacs[..m * n_free];

        let mut lower = Vec::with_capacity(m);
        let mut upper = Vec::with_capacity(m);
        for i in 0..m {
            let mut var_i = 0.0_f64;
            for a in 0..n_free {
                let ja = jac_phi[a * m + i];
                let mut sum_b = 0.0;
                for b in 0..n_free {
                    sum_b = self.cov_phi[(a, b)].mul_add(jac_phi[b * m + i], sum_b);
                }
                var_i = ja.mul_add(sum_b, var_i);
            }
            let half = crit * (var_i.max(0.0) + obs_var.max(0.0)).sqrt();
            lower.push(vals[i] - half);
            upper.push(vals[i] + half);
        }
        Ok((lower, upper))
    }

    /// Nested-model $F$-test comparing `self` (full model) against `restricted`
    /// (a simpler nested model with `restricted.dof > self.dof` fit to the same data).
    ///
    /// Valid for [`Objective::LeastSquares`] fits; for [`Objective::PoissonCash`],
    /// use [`FitReport::likelihood_ratio_test`].
    pub fn f_test(&self, restricted: &Self) -> Result<FTestResult> {
        if self.objective != Objective::LeastSquares
            || restricted.objective != Objective::LeastSquares
        {
            return Err(FitError::IncompatibleObjective {
                solver: "f_test",
                objective: "PoissonCash (use likelihood_ratio_test)",
            });
        }
        if self.n_active != restricted.n_active {
            return Err(FitError::LengthMismatch {
                field: "active data points",
                expected: self.n_active,
                got: restricted.n_active,
            });
        }
        if self.dof == 0 {
            return Err(FitError::InvalidConfig(
                "f_test requires full model dof > 0",
            ));
        }
        if restricted.dof <= self.dof {
            return Err(FitError::InvalidConfig(
                "f_test requires restricted.dof > full.dof",
            ));
        }
        let df_num = restricted.dof - self.dof;
        let df_den = self.dof;
        if self.chisq <= 0.0 {
            let (f_stat, p_value) = if restricted.chisq <= 0.0 {
                (0.0, 1.0)
            } else {
                (f64::INFINITY, 0.0)
            };
            return Ok(FTestResult {
                f_stat,
                p_value,
                df_num,
                df_den,
            });
        }
        let delta = (restricted.chisq - self.chisq).max(0.0);
        let f_stat = (delta / (df_num as f64)) / (self.chisq / (df_den as f64));
        let dist = FisherSnedecor::new(df_num as f64, df_den as f64)
            .map_err(|_| FitError::InvalidConfig("invalid F-distribution degrees of freedom"))?;
        let p_value = dist.sf(f_stat).clamp(0.0, 1.0);
        Ok(FTestResult {
            f_stat,
            p_value,
            df_num,
            df_den,
        })
    }

    /// Nested-model likelihood-ratio test comparing `self` (full model) against
    /// `restricted` (a simpler nested model with `restricted.dof > self.dof` fit
    /// to the same data) under [`Objective::PoissonCash`] or known-variance WLS
    /// (`scale_covar == false`).
    pub fn likelihood_ratio_test(&self, restricted: &Self) -> Result<LrtResult> {
        if self.objective != restricted.objective {
            return Err(FitError::InvalidConfig(
                "likelihood_ratio_test requires both reports to use the same Objective",
            ));
        }
        if self.objective == Objective::LeastSquares && (self.scale_covar || restricted.scale_covar)
        {
            return Err(FitError::InvalidConfig(
                "likelihood_ratio_test requires known variances (scale_covar == false) or PoissonCash; use f_test for scaled OLS",
            ));
        }
        if self.n_active != restricted.n_active {
            return Err(FitError::LengthMismatch {
                field: "active data points",
                expected: self.n_active,
                got: restricted.n_active,
            });
        }
        if restricted.dof <= self.dof {
            return Err(FitError::InvalidConfig(
                "likelihood_ratio_test requires restricted.dof > full.dof",
            ));
        }
        let df = restricted.dof - self.dof;
        let delta_stat = (restricted.chisq - self.chisq).max(0.0);
        let dist = ChiSquared::new(df as f64)
            .map_err(|_| FitError::InvalidConfig("invalid chi-square degrees of freedom"))?;
        let p_value = dist.sf(delta_stat).clamp(0.0, 1.0);
        Ok(LrtResult {
            delta_stat,
            p_value,
            df,
        })
    }
}

impl<X: Copy + Send + Sync + 'static> std::fmt::Display for FitReport<X> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "[[Fit Statistics]]")?;
        writeln!(
            f,
            "    status             = {:?} (converged: {})",
            self.termination,
            self.converged()
        )?;
        writeln!(
            f,
            "    objective          = {:?}",
            self.objective
        )?;
        writeln!(
            f,
            "    data points        = {} (dof = {}, free = {})",
            self.n_active,
            self.dof,
            self.compiled.n_free()
        )?;
        writeln!(
            f,
            "    iterations / evals = {} iter, {} fev, {} jev",
            self.niter, self.nfev, self.njev
        )?;
        let stat_label = match self.objective {
            Objective::LeastSquares => "chi-square",
            Objective::PoissonCash => "Cash C-stat",
            _ => "deviance",
        };
        writeln!(f, "    {stat_label:<18} = {:.6e}", self.chisq)?;
        if let Some(rchi) = self.reduced_chisq {
            writeln!(f, "    reduced stat       = {rchi:.6e}")?;
        }
        if let Some(p) = self.p_value {
            writeln!(f, "    p-value            = {p:.6e}")?;
        }
        writeln!(f, "    R-squared          = {:.6}", self.r_squared)?;
        writeln!(
            f,
            "    AIC / BIC          = {:.4} / {:.4}",
            self.aic, self.bic
        )?;
        writeln!(
            f,
            "    condition number   = {:.3e}",
            self.condition_number
        )?;

        writeln!(f, "[[Variables]]")?;
        for name in &self.param_names {
            let Some(p) = self.params.get(name.as_str()) else {
                continue;
            };
            let se = self.uncertainties.get(name).copied().unwrap_or(0.0);
            let status = if p.tie.is_some() {
                " (tied)".to_owned()
            } else if !p.vary {
                " (fixed)".to_owned()
            } else if self.at_boundary.iter().any(|b| b == name) {
                " (at boundary)".to_owned()
            } else {
                String::new()
            };
            let val_str = fmt_compact(p.value);
            let se_str = fmt_compact(se);
            if p.vary && p.tie.is_none() && p.value.abs() > 1e-30 {
                let pct = 100.0 * se / p.value.abs();
                writeln!(
                    f,
                    "    {name:<20}: {val_str:>13} +/- {se_str:<13} ({pct:>6.2}%){status}"
                )?;
            } else {
                writeln!(
                    f,
                    "    {name:<20}: {val_str:>13} +/- {se_str:<13}{status}"
                )?;
            }
        }

        if !self.derived.is_empty() {
            writeln!(f, "[[Derived]]")?;
            for (name, dv) in &self.derived {
                let val_str = fmt_compact(dv.value);
                let se_str = fmt_compact(dv.stderr);
                writeln!(f, "    {name:<20}: {val_str:>13} +/- {se_str:<13}")?;
            }
        }

        let mut strong_corrs = Vec::new();
        let n = self.param_names.len();
        for i in 0..n {
            for j in (i + 1)..n {
                let c = self.correlation[(i, j)];
                if c.abs() >= 0.5 {
                    strong_corrs.push((&self.param_names[i], &self.param_names[j], c));
                }
            }
        }
        if !strong_corrs.is_empty() {
            strong_corrs.sort_by(|a, b| b.2.abs().total_cmp(&a.2.abs()));
            writeln!(f, "[[Correlations]] (|C| >= 0.5)")?;
            for (a, b, c) in strong_corrs {
                writeln!(f, "    C({a}, {b}) = {c:+.4}")?;
            }
        }
        Ok(())
    }
}

fn fmt_compact(v: f64) -> String {
    let a = v.abs();
    if a == 0.0 || (1e-3..1e6).contains(&a) {
        format!("{v:.6}")
    } else {
        format!("{v:.4e}")
    }
}

pub(crate) fn compute_gof_p_value(
    chisq: f64,
    dof: usize,
    scale_covar: bool,
    objective: &Objective,
) -> Option<f64> {
    if dof == 0
        || (scale_covar && matches!(objective, Objective::LeastSquares))
        || !chisq.is_finite()
    {
        return None;
    }
    let dist = ChiSquared::new(dof as f64).ok()?;
    Some(dist.sf(chisq.max(0.0)).clamp(0.0, 1.0))
}
