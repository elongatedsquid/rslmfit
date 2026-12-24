//! Rich [`FitReport<X>`] containing converged parameters, covariances,
//! delta-method derived quantities, goodness-of-fit statistics, and curve evaluators.

use std::collections::BTreeMap;

use nalgebra::{DMatrix, DVector};
#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};
use statrs::distribution::{ChiSquared, ContinuousCDF, FisherSnedecor, Normal, StudentsT};

use crate::autodiff::Dual;
use crate::error::{FitError, Result};
use crate::objective::{Loss, Objective, ResolvedWeights, Weights};
use crate::params::{ParamKey, Parameters, Tie};
use crate::prior::{Prior, add_priors_covariance_hessian};
use crate::tape::{CompiledModel, EvalScratch};

/// Small-sample leverage adjustment for Huber–White sandwich covariance estimators.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum SandwichKind {
    /// Classic White (1980) asymptotic sandwich (no finite-sample correction).
    #[default]
    Hc0,
    /// Degrees-of-freedom scaled sandwich $\frac{N}{N - p} \Sigma_{\text{HC0}}$.
    Hc1,
    /// MacKinnon–White leverage-adjusted meat $\frac{1}{1 - h_{ii}}$.
    Hc2,
    /// Davidson–MacKinnon jackknife-approximating meat $\frac{1}{(1 - h_{ii})^2}$ (recommended for small $N$).
    Hc3,
}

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
    /// Stopped early by a user-supplied iteration callback.
    UserStopped,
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

/// Kaastra (2017) and Bonamente (2020) exact low-count Poisson Cash-statistic
/// goodness-of-fit test.
///
/// Computes the exact finite-count expected value and variance of the Cash statistic
/// across active bins under the fitted Poisson rates $\hat{\mu}_i$, applying the
/// Bonamente (2020) degrees-of-freedom reduction for the $p_{\text{eff}}$ parameters
/// estimated from the data so both low-count ($\mu_i \ll 1$) and high-count
/// ($\mu_i \gg 1$, where $C \to \chi^2_{N - p}$) regimes are unbiased.
///
/// # References
/// - Kaastra, J. S. (2017), *"Use of C-stat in testing models for X-ray spectra"*,
///   *Astron. Astrophys.* 605, A51 (<https://doi.org/10.1051/0004-6361/201629319>).
/// - Bonamente, M. (2020), *"Distribution of the C statistic with applications to
///   the sample mean of Poisson data"*, *J. Appl. Stat.* 47(11), 2044–2065
///   (<https://doi.org/10.1080/02664763.2019.1704703>).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct KaastraGof {
    /// Observed Cash deviance $C(\hat{\theta})$.
    pub c_stat: f64,
    /// Expected Cash deviance $C_e$ after Bonamente (2020) fitted-parameter adjustment.
    pub expected_c: f64,
    /// Variance of the Cash deviance $C_v$ after Bonamente (2020) fitted-parameter adjustment.
    pub variance_c: f64,
    /// Unadjusted parent-model expected deviance $\sum_{i \in \text{active}} C_e(\hat{\mu}_i)$ (Kaastra 2017).
    pub raw_expected_c: f64,
    /// Unadjusted parent-model deviance variance $\sum_{i \in \text{active}} C_v(\hat{\mu}_i)$ (Kaastra 2017).
    pub raw_variance_c: f64,
    /// Effective number of fitted parameters subtracted ($p_{\text{eff}} = \text{EDF}$).
    pub effective_params: f64,
    /// Standardized $z$-score $(C - C_e) / \sqrt{C_v}$.
    pub z_score: f64,
    /// Upper-tail normal-approximation goodness-of-fit $p$-value $P(Z \ge z)$.
    pub p_value: f64,
}

/// Residual and influence diagnostics for a converged fit.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct FitDiagnostics {
    /// Hat-matrix diagonal leverages $h_{ii} \in [0, 1]$ for each observation.
    pub leverage: Vec<f64>,
    /// Internally Studentized residuals $r_i / (\hat{\sigma} \sqrt{1 - h_{ii}})$.
    pub studentized_residuals: Vec<f64>,
    /// Cook's distance $D_i = \frac{r_i^2}{p \hat{\sigma}^2} \frac{h_{ii}}{(1 - h_{ii})^2}$ for each observation.
    pub cooks_distance: Vec<f64>,
    /// Durbin–Watson autocorrelation statistic ($\approx 2$ for uncorrelated residuals).
    pub durbin_watson: f64,
    /// Wald–Wolfowitz runs-test $z$-score on the signs of active weighted residuals.
    pub runs_z: f64,
    /// Two-sided Wald–Wolfowitz runs-test $p$-value.
    pub runs_p_value: f64,
    /// Stephens-adjusted Anderson–Darling $A^{*2}$ normality statistic on active weighted residuals.
    pub anderson_darling: f64,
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
    /// Effective degrees of freedom $\operatorname{tr}(\Sigma_{\phi,\text{unscaled}} J_{\text{data}}^T J_{\text{data}})$
    /// (equals `n_free` when unpenalized, strictly less than `n_free` under active MAP/smoothness priors).
    pub effective_dof: f64,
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
    /// Per-iteration total objective cost recorded when history recording is enabled.
    pub cost_history: Vec<f64>,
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
    pub(crate) var_scale: f64,
    pub(crate) is_unweighted: bool,
    pub(crate) loss: Loss,
    pub(crate) priors: Vec<Prior>,
    pub(crate) objective: Objective,
    pub(crate) n_active: usize,
    pub(crate) active_mask: Option<Vec<bool>>,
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
    /// Effective degrees of freedom $\operatorname{tr}(\Sigma_{\phi,\text{unscaled}} J_{\text{data}}^T J_{\text{data}})$
    /// (equals `n_free` when unpenalized, strictly less than `n_free` under active MAP/smoothness priors).
    pub effective_dof: f64,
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
    /// Per-iteration total objective cost recorded when history recording is enabled.
    pub cost_history: Vec<f64>,
    /// How the reported covariance treated box bounds.
    pub(crate) covariance_mode: crate::solver::CovarianceMode,
}

impl<X: Copy + Send + Sync + 'static> FitReport<X> {
    /// How `covariance`, `uncertainties` and derived standard errors treated parameters at
    /// a box bound (see [`CovarianceMode`](crate::solver::CovarianceMode)). Reports produced
    /// directly by a [`Solver`](crate::solver::Solver) are `Conditional` until the
    /// [`FitBuilder`](crate::solver::FitBuilder) applies the requested mode.
    #[inline]
    pub const fn covariance_mode(&self) -> crate::solver::CovarianceMode {
        self.covariance_mode
    }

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

    /// Robust [`Loss`] used during the fit.
    #[inline]
    pub const fn loss(&self) -> Loss {
        self.loss
    }

    /// Statistical [`Objective`] minimized during the fit.
    #[inline]
    pub const fn objective(&self) -> &Objective {
        &self.objective
    }

    /// Whether residual variance scaling (`scale_covar`) was active during the fit.
    #[inline]
    pub const fn scale_covar(&self) -> bool {
        self.scale_covar
    }

    /// MAP [`Prior`] penalties applied during the fit.
    #[inline]
    pub fn priors(&self) -> &[Prior] {
        &self.priors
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
        Ok(y.iter()
            .zip(fitted.iter())
            .map(|(&yi, &fi)| yi - fi)
            .collect())
    }

    /// Compute weighted (or GLS-whitened $L^{-1} r$) residuals.
    pub fn weighted_residuals(&self, x: &[X], y: &[f64], weights: &Weights) -> Result<Vec<f64>> {
        let mut res = self.residuals(x, y)?;
        match weights.resolve_whitening(y)? {
            ResolvedWeights::Unweighted => {}
            ResolvedWeights::Diag(sw_vec) => {
                for (ri, &swi) in res.iter_mut().zip(sw_vec.iter()) {
                    *ri *= swi;
                }
            }
            ResolvedWeights::Cholesky(l) => {
                let r_vec = DVector::from_column_slice(&res);
                let z = l
                    .solve_lower_triangular(&r_vec)
                    .ok_or(FitError::SingularCovariance)?;
                res.copy_from_slice(z.as_slice());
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
            effective_dof: self.effective_dof,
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
            cost_history: self.cost_history.clone(),
        }
    }

    /// Compute the pointwise `sigma_level`-$\sigma$ prediction uncertainty band
    /// `(lower, upper)` around the fitted curve at `x` via
    /// $\sigma_f(x_i) = \sqrt{(\mathbf{J}_\phi \mathbf{\Sigma}_\phi \mathbf{J}_\phi^T)_{ii}}$.
    pub fn eval_uncertainty_band(&self, x: &[X], sigma_level: f64) -> Result<(Vec<f64>, Vec<f64>)> {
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
        let p = 0.5f64.mul_add(confidence, 0.5);
        if !(0.5..=1.0 - 1e-15).contains(&p) {
            return Err(FitError::InvalidConfig(
                "confidence level too close to 1.0 for finite Student-t quantile",
            ));
        }
        let dist = StudentsT::new(0.0, 1.0, dof as f64)
            .map_err(|_| FitError::InvalidConfig("invalid Student-t degrees of freedom"))?;
        let crit = dist.inverse_cdf(p);
        if !crit.is_finite() {
            return Err(FitError::InvalidConfig(
                "Student-t quantile overflowed to non-finite",
            ));
        }
        Ok(crit)
    }

    fn normal_critical(confidence: f64) -> Result<f64> {
        Self::validate_confidence(confidence)?;
        let p = 0.5f64.mul_add(confidence, 0.5);
        if !(0.5..=1.0 - 1e-15).contains(&p) {
            return Err(FitError::InvalidConfig(
                "confidence level too close to 1.0 for finite Normal quantile",
            ));
        }
        let dist = Normal::new(0.0, 1.0)
            .map_err(|_| FitError::InvalidConfig("failed to construct standard normal"))?;
        let crit = dist.inverse_cdf(p);
        if !crit.is_finite() {
            return Err(FitError::InvalidConfig(
                "Normal quantile overflowed to non-finite",
            ));
        }
        Ok(crit)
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
    pub fn confidence_interval(&self, key: impl ParamKey, confidence: f64) -> Result<(f64, f64)> {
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
    pub fn eval_confidence_band(&self, x: &[X], confidence: f64) -> Result<(Vec<f64>, Vec<f64>)> {
        let crit = self.critical_multiplier(confidence)?;
        self.eval_uncertainty_band(x, crit)
    }

    /// Pointwise prediction band `(lower, upper)` for a **new observation** at `x`
    /// at coverage `confidence` $\in (0, 1)$:
    /// $f(x_i) \pm t_{\text{crit}} \sqrt{\sigma_f(x_i)^2 + s^2}$.
    ///
    /// For unweighted OLS (`scale_covar == true`), $s^2 = \text{RSS} / \text{dof}$ in
    /// physical $y$-units. For heteroscedastic weighted fits, prefer
    /// [`FitReport::eval_prediction_band_with_sigma`] to supply the per-point noise
    /// standard deviations $\sigma_{\text{new}}(x_i)$ explicitly.
    ///
    /// Returns [`FitError::IncompatibleObjective`] for non-`LeastSquares` objectives.
    pub fn eval_prediction_band(&self, x: &[X], confidence: f64) -> Result<(Vec<f64>, Vec<f64>)> {
        if self.objective != Objective::LeastSquares {
            return Err(FitError::IncompatibleObjective {
                solver: "eval_prediction_band",
                objective: "non-LeastSquares",
            });
        }
        let crit = self.critical_multiplier(confidence)?;
        let obs_var = if self.scale_covar {
            if self.dof == 0 {
                return Err(FitError::InvalidConfig(
                    "eval_prediction_band with estimated variance requires dof > 0",
                ));
            }
            if self.is_unweighted {
                self.reduced_chisq.unwrap_or(self.rss / (self.dof as f64))
            } else {
                // Physical y-unit residual variance when weights were supplied
                self.rss / (self.dof as f64)
            }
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

    /// Pointwise prediction band `(fitted, lower, upper)` for new observations at `x`
    /// with known per-point noise standard deviations `sigma_new` at coverage `confidence` $\in (0, 1)$:
    /// $f(x_i) \pm c_{\text{crit}} \sqrt{\sigma_f(x_i)^2 + s_{\text{scale}} \sigma_{\text{new}, i}^2}$.
    pub fn eval_prediction_band_with_sigma(
        &self,
        x: &[X],
        sigma_new: &[f64],
        confidence: f64,
    ) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        if self.objective != Objective::LeastSquares {
            return Err(FitError::IncompatibleObjective {
                solver: "eval_prediction_band_with_sigma",
                objective: "non-LeastSquares",
            });
        }
        if x.len() != sigma_new.len() {
            return Err(FitError::LengthMismatch {
                field: "sigma_new",
                expected: x.len(),
                got: sigma_new.len(),
            });
        }
        if sigma_new.iter().any(|&s| !s.is_finite() || s < 0.0) {
            return Err(FitError::InvalidConfig(
                "sigma_new must contain finite non-negative standard deviations",
            ));
        }
        let crit = self.critical_multiplier(confidence)?;
        let scale_factor = if self.scale_covar {
            self.reduced_chisq.ok_or(FitError::InvalidConfig(
                "eval_prediction_band_with_sigma with estimated variance requires dof > 0",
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
            let obs_var_i = scale_factor.max(0.0) * sigma_new[i] * sigma_new[i];
            let half = crit * (var_i.max(0.0) + obs_var_i).sqrt();
            lower.push(vals[i] - half);
            upper.push(vals[i] + half);
        }
        Ok((vals.to_vec(), lower, upper))
    }

    /// Nested-model $F$-test comparing `self` (full model) against `restricted`
    /// (a simpler nested model with `restricted.dof > self.dof` fit to the same data).
    ///
    /// Valid for [`Objective::LeastSquares`] fits; for likelihood objectives,
    /// use [`FitReport::likelihood_ratio_test`].
    pub fn f_test(&self, restricted: &Self) -> Result<FTestResult> {
        if self.objective != Objective::LeastSquares
            || restricted.objective != Objective::LeastSquares
        {
            return Err(FitError::IncompatibleObjective {
                solver: "f_test",
                objective: "non-LeastSquares (use likelihood_ratio_test)",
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
        if self.chisq < f64::MIN_POSITIVE {
            let (f_stat, p_value) = if restricted.chisq < f64::MIN_POSITIVE {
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
        let denom = self.chisq / (df_den as f64);
        let f_stat = if denom <= 0.0 {
            if delta <= 0.0 { 0.0 } else { f64::INFINITY }
        } else {
            (delta / (df_num as f64)) / denom
        };
        let dist = FisherSnedecor::new(df_num as f64, df_den as f64)
            .map_err(|_| FitError::InvalidConfig("invalid F-distribution degrees of freedom"))?;
        let p_value = if !f_stat.is_finite() {
            0.0
        } else if f_stat < f64::MIN_POSITIVE {
            1.0
        } else {
            dist.sf(f_stat).clamp(0.0, 1.0)
        };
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
        let p_value = if delta_stat < f64::MIN_POSITIVE {
            // Subnormal statistics underflow to `0` inside statrs' `gamma_ur` (panics).
            1.0
        } else {
            dist.sf(delta_stat).clamp(0.0, 1.0)
        };
        Ok(LrtResult {
            delta_stat,
            p_value,
            df,
        })
    }

    /// Evaluate an arbitrary cross-component derived quantity defined by a [`Tie`]
    /// (typically created via [`crate::tie_expr!`]) and propagate its $1\sigma$
    /// uncertainty via exact forward-mode [`Dual`] autodiff and the delta method:
    /// $\sigma_g = \sqrt{\nabla_\theta g^T \Sigma_\theta \nabla_\theta g}$.
    pub fn eval_derived(&self, expr: &Tie) -> Result<DerivedValue> {
        let n_total = self.param_names.len();
        let mut grad = vec![0.0_f64; n_total];

        let value = match expr {
            Tie::Alias(target) => {
                let idx = self.param_index(target)?;
                grad[idx] = 1.0;
                self.params.value(target.as_str())?
            }
            Tie::Scale { target, factor } => {
                let idx = self.param_index(target)?;
                grad[idx] = *factor;
                factor * self.params.value(target.as_str())?
            }
            Tie::Affine {
                target,
                scale,
                offset,
            } => {
                let idx = self.param_index(target)?;
                grad[idx] = *scale;
                scale.mul_add(self.params.value(target.as_str())?, *offset)
            }
            Tie::LinearComb { terms, offset } => {
                let mut v = *offset;
                for (name, coeff) in terms {
                    let idx = self.param_index(name)?;
                    grad[idx] += coeff;
                    v = coeff.mul_add(self.params.value(name.as_str())?, v);
                }
                v
            }
            Tie::Expr(nl) => {
                let k = nl.inputs.len();
                let mut indices = Vec::with_capacity(k);
                let mut vals = Vec::with_capacity(k);
                for name in &nl.inputs {
                    indices.push(self.param_index(name)?);
                    vals.push(self.params.value(name.as_str())?);
                }
                let val = nl.kernel.eval_f64(&vals);
                if !val.is_finite() {
                    return Err(FitError::NonFiniteEvaluation);
                }
                let mut dual_inputs: Vec<Dual> = vals.iter().map(|&v| Dual::constant(v)).collect();
                for j in 0..k {
                    dual_inputs[j] = Dual::variable(vals[j]);
                    let out = nl.kernel.eval_dual(&dual_inputs);
                    if !out.eps.is_finite() {
                        return Err(FitError::NonFiniteEvaluation);
                    }
                    grad[indices[j]] += out.eps;
                    dual_inputs[j] = Dual::constant(vals[j]);
                }
                val
            }
        };

        let mut var = 0.0_f64;
        for i in 0..n_total {
            if grad[i] == 0.0 {
                continue;
            }
            let mut sum_j = 0.0_f64;
            for j in 0..n_total {
                if grad[j] != 0.0 {
                    sum_j = self.covariance[(i, j)].mul_add(grad[j], sum_j);
                }
            }
            var = grad[i].mul_add(sum_j, var);
        }
        if !value.is_finite() || !var.is_finite() {
            return Err(FitError::NonFiniteEvaluation);
        }
        Ok(DerivedValue {
            value,
            stderr: var.max(0.0).sqrt(),
        })
    }

    fn param_index(&self, name: &str) -> Result<usize> {
        self.param_names
            .iter()
            .position(|n| n == name)
            .ok_or_else(|| FitError::UnknownParameter(name.to_owned()))
    }

    /// Compute the Huber–White heteroscedasticity- and misspecification-robust
    /// sandwich covariance matrix $\Sigma_{\text{sw}} = M (H^{-1} B H^{-1}) M^T$
    /// in physical parameter space (HC0; see [`FitReport::sandwich_covariance_hc`]
    /// for HC1/HC2/HC3 finite-sample leverage adjustments).
    pub fn sandwich_covariance(
        &self,
        x: &[X],
        y: &[f64],
        weights: &Weights,
        loss: Loss,
    ) -> Result<DMatrix<f64>> {
        self.sandwich_covariance_hc(x, y, weights, loss, SandwichKind::Hc0)
    }

    /// Compute the Huber–White sandwich covariance matrix with selectable
    /// finite-sample adjustment ([`SandwichKind::Hc0`], `Hc1`, `Hc2`, or `Hc3`).
    pub fn sandwich_covariance_hc(
        &self,
        x: &[X],
        y: &[f64],
        weights: &Weights,
        loss: Loss,
        kind: SandwichKind,
    ) -> Result<DMatrix<f64>> {
        if x.len() != y.len() {
            return Err(FitError::LengthMismatch {
                field: "y",
                expected: x.len(),
                got: y.len(),
            });
        }
        if !matches!(
            self.objective,
            Objective::LeastSquares | Objective::StudentT { .. }
        ) {
            return Err(FitError::IncompatibleObjective {
                solver: "sandwich_covariance",
                objective: "non-LeastSquares/StudentT",
            });
        }
        loss.validate()?;
        let m = x.len();
        let p = self.compiled.n_free();
        let n_total = self.compiled.n_total_params();
        if p == 0 {
            return Ok(DMatrix::zeros(n_total, n_total));
        }

        let mut scratch = EvalScratch::new(&self.compiled, m);
        let _ = self
            .compiled
            .eval_and_jacobian(&mut scratch, x, &self.phi)?;
        let vals = &scratch.reg_vals[..m];
        let jac_phi = &scratch.reg_jacs[..m * p];

        // Resolve whitened residuals and Jacobian rows.
        let mut r_w = vec![0.0_f64; m];
        let mut j_w = DMatrix::<f64>::zeros(m, p);
        let mut n_act = 0_usize;
        match weights.resolve_whitening(y)? {
            ResolvedWeights::Cholesky(l) => {
                let diff =
                    DVector::from_iterator(m, y.iter().zip(vals.iter()).map(|(&yi, &fi)| yi - fi));
                let z = l
                    .solve_lower_triangular(&diff)
                    .ok_or(FitError::SingularCovariance)?;
                for i in 0..m {
                    r_w[i] = z[i];
                }
                for c in 0..p {
                    let col = DVector::from_column_slice(&jac_phi[c * m..(c + 1) * m]);
                    let jz = l
                        .solve_lower_triangular(&col)
                        .ok_or(FitError::SingularCovariance)?;
                    for i in 0..m {
                        j_w[(i, c)] = jz[i];
                    }
                }
                n_act = m;
            }
            ResolvedWeights::Diag(sw) => {
                for i in 0..m {
                    let swi = sw[i];
                    if swi > 0.0 {
                        n_act += 1;
                    }
                    r_w[i] = swi * (y[i] - vals[i]);
                    for c in 0..p {
                        j_w[(i, c)] = swi * jac_phi[c * m + i];
                    }
                }
            }
            ResolvedWeights::Unweighted => {
                for i in 0..m {
                    r_w[i] = y[i] - vals[i];
                    for c in 0..p {
                        j_w[(i, c)] = jac_phi[c * m + i];
                    }
                }
                n_act = m;
            }
        }

        // Assemble bread H in latent phi space first (including MAP/smoothness prior Hessian),
        // so HC2/HC3 leverages h_ii use the exact penalized bread inverse when priors are active.
        let mut bread = DMatrix::<f64>::zeros(p, p);
        let mut row_hw = vec![0.0_f64; m];
        let mut row_score = vec![0.0_f64; m];
        for i in 0..m {
            let ri = r_w[i];
            let s = ri * ri;
            let (h_w, score_i) = match self.objective {
                Objective::StudentT { nu } => {
                    let denom = nu + s;
                    let d1 = (nu + 1.0) / denom;
                    let hw = (nu + 1.0) * (nu - s) / (denom * denom);
                    (hw, d1 * ri)
                }
                _ => {
                    let (_, d1, d2) = loss.eval_rho_d1_d2(s);
                    let hw = 2.0f64.mul_add(s * d2, d1);
                    (hw, d1 * ri)
                }
            };
            row_hw[i] = h_w;
            row_score[i] = score_i;
            for a in 0..p {
                let ja = j_w[(i, a)];
                for b in a..p {
                    bread[(a, b)] = (h_w * ja).mul_add(j_w[(i, b)], bread[(a, b)]);
                }
            }
        }
        for a in 0..p {
            for b in 0..a {
                bread[(a, b)] = bread[(b, a)];
            }
        }

        // Include prior Hessian in bread when MAP priors were used in the fit.
        if !self.priors.is_empty() {
            let mut dummy_rhs = DVector::<f64>::zeros(p);
            let _ = add_priors_covariance_hessian(
                &self.priors,
                self.compiled.mapping(),
                &scratch,
                &mut bread,
                &mut dummy_rhs,
            )?;
        }

        let h_inv = sym_equilibrated_pinv(&bread);

        // Compute leverages h_ii for HC2/HC3:
        // - Unpenalized: thin SVD of J_w (avoids squaring condition number).
        // - Penalized (including p >= N P-splines): penalized hat-matrix diagonal
        //   h_ii = w_{bread,i} * j_{w,i}^T H_{bread}^+ j_{w,i} in [0, 1).
        let leverages: Vec<f64> = if matches!(kind, SandwichKind::Hc2 | SandwichKind::Hc3) && m > 0
        {
            let mut h = vec![0.0_f64; m];
            if self.priors.is_empty() {
                let svd = j_w.clone().svd(true, false);
                if let Some(u) = &svd.u {
                    let s_max = svd.singular_values.iter().copied().fold(0.0_f64, f64::max);
                    let tol = s_max * 1e-13;
                    let k = svd.singular_values.len();
                    for i in 0..m {
                        let mut hii = 0.0_f64;
                        for j in 0..k {
                            if svd.singular_values[j] > tol {
                                let uij = u[(i, j)];
                                hii = uij.mul_add(uij, hii);
                            }
                        }
                        h[i] = hii.clamp(0.0, 1.0 - 1e-12);
                    }
                }
            } else {
                for i in 0..m {
                    let mut quad = 0.0_f64;
                    for a in 0..p {
                        let ja = j_w[(i, a)];
                        let mut s_b = 0.0_f64;
                        for b in 0..p {
                            s_b = h_inv[(a, b)].mul_add(j_w[(i, b)], s_b);
                        }
                        quad = ja.mul_add(s_b, quad);
                    }
                    let w_h = row_hw[i].max(0.0);
                    h[i] = (w_h * quad).clamp(0.0, 1.0 - 1e-12);
                }
            }
            h
        } else {
            vec![0.0; m]
        };

        let mut meat = DMatrix::<f64>::zeros(p, p);
        for i in 0..m {
            let score_i = row_score[i];
            let hc_mult = match kind {
                SandwichKind::Hc0 | SandwichKind::Hc1 => 1.0,
                SandwichKind::Hc2 => 1.0 / (1.0 - leverages[i]),
                SandwichKind::Hc3 => {
                    let omh = 1.0 - leverages[i];
                    1.0 / (omh * omh)
                }
            };
            let b_w = hc_mult * score_i * score_i;
            for a in 0..p {
                let ja = j_w[(i, a)];
                for b in a..p {
                    meat[(a, b)] = (b_w * ja).mul_add(j_w[(i, b)], meat[(a, b)]);
                }
            }
        }
        for a in 0..p {
            for b in 0..a {
                meat[(a, b)] = meat[(b, a)];
            }
        }

        let mut cov_phi_sw = &h_inv * &meat * &h_inv;
        if kind == SandwichKind::Hc1 {
            let denom = if self.priors.is_empty() {
                (n_act.saturating_sub(p)) as f64
            } else {
                (n_act as f64) - self.effective_dof
            };
            if denom > 1e-6 {
                cov_phi_sw *= (n_act as f64) / denom;
            }
        }

        // Map to physical parameter space via M = d(theta)/d(phi).
        let mut m_mat = DMatrix::<f64>::zeros(n_total, p);
        for c in 0..p {
            for r in 0..n_total {
                m_mat[(r, c)] = scratch.m_jac[c * n_total + r];
            }
        }
        Ok(&m_mat * &cov_phi_sw * m_mat.transpose())
    }

    /// Compute Huber–White sandwich $1\sigma$ standard errors keyed by parameter name.
    pub fn sandwich_stderr(
        &self,
        x: &[X],
        y: &[f64],
        weights: &Weights,
        loss: Loss,
    ) -> Result<BTreeMap<String, f64>> {
        let cov = self.sandwich_covariance(x, y, weights, loss)?;
        let mut out = BTreeMap::new();
        for (i, name) in self.param_names.iter().enumerate() {
            out.insert(name.clone(), cov[(i, i)].max(0.0).sqrt());
        }
        Ok(out)
    }

    /// Kaastra (2017) and Bonamente (2020) exact low-count Poisson Cash-statistic
    /// goodness-of-fit test.
    ///
    /// Automatically honors any zero-weight masked channels (`w_i = 0`) that were excluded
    /// during fitting. To evaluate against an explicit alternative [`Weights`] mask, call
    /// [`FitReport::kaastra_gof_weighted`].
    ///
    /// Returns [`FitError::IncompatibleObjective`] if the report was not fitted with
    /// [`Objective::PoissonCash`].
    pub fn kaastra_gof(&self, x: &[X]) -> Result<KaastraGof> {
        if let Some(ref mask) = self.active_mask {
            let ws: Vec<f64> = mask.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect();
            return self.kaastra_gof_weighted(x, &Weights::Direct(ws));
        }
        self.kaastra_gof_weighted(x, &Weights::Unweighted)
    }

    /// Kaastra (2017) and Bonamente (2020) exact low-count Poisson Cash-statistic
    /// goodness-of-fit test supporting zero-weight masked channels (`Weights::Direct`).
    ///
    /// Evaluates exact per-bin Cash moments $(C_e(\hat{\mu}_i), C_v(\hat{\mu}_i))$ over active
    /// bins (`sw_i > 0`) and subtracts the Bonamente (2020) finite-count parameter-estimation
    /// reduction $p_{\text{eff}} \cdot C_e(\bar{M})$ and $p_{\text{eff}} \cdot C_v(\bar{M})$
    /// at $\bar{M} = \left(\sum_{i \in \text{active}} \hat{\mu}_i\right) / p_{\text{eff}}$.
    pub fn kaastra_gof_weighted(&self, x: &[X], weights: &Weights) -> Result<KaastraGof> {
        if self.objective != Objective::PoissonCash {
            return Err(FitError::IncompatibleObjective {
                solver: "kaastra_gof",
                objective: "non-PoissonCash",
            });
        }
        let m = x.len();
        let active_mask: Option<Vec<bool>> = match weights {
            Weights::Unweighted => None,
            Weights::Direct(ws) => {
                if ws.len() != m {
                    return Err(FitError::LengthMismatch {
                        field: "weights",
                        expected: m,
                        got: ws.len(),
                    });
                }
                if ws.iter().any(|w| !w.is_finite()) {
                    return Err(FitError::NonFiniteInput("weights"));
                }
                if ws.iter().any(|&w| w < 0.0) {
                    return Err(FitError::InvalidConfig(
                        "Weights::Direct requires non-negative weights",
                    ));
                }
                Some(ws.iter().map(|&w| w > 0.0).collect())
            }
            Weights::Sigma(sigmas) => {
                if sigmas.len() != m {
                    return Err(FitError::LengthMismatch {
                        field: "sigma",
                        expected: m,
                        got: sigmas.len(),
                    });
                }
                Some(vec![true; m])
            }
            Weights::PoissonNeyman { floor } => {
                if !floor.is_finite() || *floor <= 0.0 {
                    return Err(FitError::InvalidConfig(
                        "Weights::PoissonNeyman floor must be strictly positive",
                    ));
                }
                Some(vec![true; m])
            }
            Weights::Covariance(_) => {
                return Err(FitError::InvalidConfig(
                    "Weights::Covariance cannot be used with kaastra_gof_weighted",
                ));
            }
        };
        let n_act = active_mask
            .as_ref()
            .map_or(m, |mask| mask.iter().filter(|&&b| b).count());
        if n_act != self.n_active {
            return Err(FitError::LengthMismatch {
                field: "active x bins",
                expected: self.n_active,
                got: n_act,
            });
        }

        let mu = self.eval(x)?;
        let mut raw_expected_c = 0.0_f64;
        let mut raw_variance_c = 0.0_f64;
        let mut total_mu = 0.0_f64;
        for (i, &m_i) in mu.iter().enumerate() {
            if active_mask.as_ref().is_some_and(|mask| !mask[i]) {
                continue;
            }
            if !m_i.is_finite() || m_i <= 0.0 {
                return Err(FitError::NonFiniteEvaluation);
            }
            let (ce, cv) = kaastra_bin_moments(m_i);
            raw_expected_c += ce;
            raw_variance_c += cv;
            total_mu += m_i;
        }

        let effective_params = self.effective_dof.clamp(0.0, n_act as f64);
        let (expected_c, variance_c) = if effective_params > 1e-12 && total_mu > 0.0 {
            let mu_per_param = (total_mu / effective_params).max(1e-30);
            let (ce_p, cv_p) = kaastra_bin_moments(mu_per_param);
            let delta_ce = effective_params * ce_p;
            let delta_cv = effective_params * cv_p;
            let resid_frac = if n_act > 0 {
                (((n_act as f64) - effective_params) / (n_act as f64)).max(0.0)
            } else {
                0.0
            };
            let min_ce = 0.1 * raw_expected_c * resid_frac;
            let min_cv = 0.1 * raw_variance_c * resid_frac;
            (
                (raw_expected_c - delta_ce).max(min_ce),
                (raw_variance_c - delta_cv).max(min_cv),
            )
        } else {
            (raw_expected_c, raw_variance_c)
        };

        let c_stat = self.chisq;
        let z_score = if variance_c > 0.0 {
            (c_stat - expected_c) / variance_c.sqrt()
        } else {
            0.0
        };
        let p_value = Normal::new(0.0, 1.0)
            .map(|d| d.sf(z_score).clamp(0.0, 1.0))
            .unwrap_or(f64::NAN);
        Ok(KaastraGof {
            c_stat,
            expected_c,
            variance_c,
            raw_expected_c,
            raw_variance_c,
            effective_params,
            z_score,
            p_value,
        })
    }

    /// Compute residual and influence diagnostics (hat-matrix leverage $h_{ii}$,
    /// Studentized residuals, Cook's distance $D_i$, Durbin–Watson statistic,
    /// Wald–Wolfowitz runs test, and Stephens-adjusted Anderson–Darling $A^{*2}$).
    pub fn diagnostics(&self, x: &[X], y: &[f64], weights: &Weights) -> Result<FitDiagnostics> {
        if x.len() != y.len() {
            return Err(FitError::LengthMismatch {
                field: "y",
                expected: x.len(),
                got: y.len(),
            });
        }
        let m = x.len();
        let p = self.compiled.n_free();
        let mut scratch = EvalScratch::new(&self.compiled, m);
        let _ = self
            .compiled
            .eval_and_jacobian(&mut scratch, x, &self.phi)?;
        let vals = &scratch.reg_vals[..m];
        let jac_phi = &scratch.reg_jacs[..m * p];

        let mut r_w = vec![0.0_f64; m];
        let mut active = vec![true; m];
        let mut j_w = DMatrix::<f64>::zeros(m, p);
        match weights.resolve_whitening(y)? {
            ResolvedWeights::Cholesky(l) => {
                let diff =
                    DVector::from_iterator(m, y.iter().zip(vals.iter()).map(|(&yi, &fi)| yi - fi));
                let z = l
                    .solve_lower_triangular(&diff)
                    .ok_or(FitError::SingularCovariance)?;
                for i in 0..m {
                    r_w[i] = z[i];
                }
                for c in 0..p {
                    let col = DVector::from_column_slice(&jac_phi[c * m..(c + 1) * m]);
                    let jz = l
                        .solve_lower_triangular(&col)
                        .ok_or(FitError::SingularCovariance)?;
                    for i in 0..m {
                        j_w[(i, c)] = jz[i];
                    }
                }
            }
            ResolvedWeights::Diag(sw) => {
                for i in 0..m {
                    let swi = sw[i];
                    active[i] = swi > 0.0;
                    r_w[i] = swi * (y[i] - vals[i]);
                    for c in 0..p {
                        j_w[(i, c)] = swi * jac_phi[c * m + i];
                    }
                }
            }
            ResolvedWeights::Unweighted => {
                for i in 0..m {
                    r_w[i] = y[i] - vals[i];
                    for c in 0..p {
                        j_w[(i, c)] = jac_phi[c * m + i];
                    }
                }
            }
        }

        // Apply GLM Fisher weighting for non-LeastSquares objectives so leverage &
        // Pearson residuals match the exact GLM hat matrix.
        match &self.objective {
            Objective::PoissonCash => {
                for i in 0..m {
                    if !active[i] {
                        continue;
                    }
                    let inv_sqrt_f = 1.0 / vals[i].max(1e-12).sqrt();
                    r_w[i] = (y[i] - vals[i]) * inv_sqrt_f;
                    for c in 0..p {
                        j_w[(i, c)] = jac_phi[c * m + i] * inv_sqrt_f;
                    }
                }
            }
            Objective::NegativeBinomial { alpha } => {
                for i in 0..m {
                    if !active[i] {
                        continue;
                    }
                    let fi = vals[i].max(1e-12);
                    let inv_sqrt_v = 1.0 / (fi * alpha.mul_add(fi, 1.0)).sqrt();
                    r_w[i] = (y[i] - fi) * inv_sqrt_v;
                    for c in 0..p {
                        j_w[(i, c)] = jac_phi[c * m + i] * inv_sqrt_v;
                    }
                }
            }
            Objective::Binomial => {
                let sw_opt = weights.resolve_sqrt_weights(y)?;
                for i in 0..m {
                    if !active[i] {
                        continue;
                    }
                    let ni = sw_opt.as_ref().map_or(1.0, |s| s[i] * s[i]);
                    let fi = vals[i].clamp(1e-12, 1.0 - 1e-12);
                    let w_s = (ni / (fi * (1.0 - fi))).sqrt();
                    r_w[i] = w_s * (y[i] - fi);
                    for c in 0..p {
                        j_w[(i, c)] = w_s * jac_phi[c * m + i];
                    }
                }
            }
            Objective::PoissonWStat {
                bg_counts,
                exposure_ratio,
            } => {
                let alpha = *exposure_ratio;
                let a2 = alpha * alpha;
                for i in 0..m {
                    if !active[i] {
                        continue;
                    }
                    let (_, mu_s, b_hat) = crate::solvers::common::wstat_bin_profile(
                        vals[i].max(0.0),
                        y[i],
                        bg_counts[i],
                        alpha,
                    )?;
                    let eff_var = a2.mul_add(b_hat, mu_s).max(1e-12);
                    let fisher_sqrt = 1.0 / eff_var.sqrt();
                    r_w[i] = (y[i] - alpha.mul_add(bg_counts[i], vals[i])) * fisher_sqrt;
                    for c in 0..p {
                        j_w[(i, c)] = jac_phi[c * m + i] * fisher_sqrt;
                    }
                }
            }
            Objective::StudentT { nu } => {
                let s_t = ((nu + 1.0) / (nu + 3.0)).sqrt();
                for i in 0..m {
                    r_w[i] *= s_t;
                    for c in 0..p {
                        j_w[(i, c)] *= s_t;
                    }
                }
            }
            _ => {}
        }

        // Leverage h_ii:
        // - Unpenalized: ||U_{i,:}||^2 from thin SVD of J_w (numerical rank-safe).
        // - Penalized: [J_w (J_w^T J_w + H_prior)^+ J_w^T]_{ii} in [0, 1] (so p >= N P-splines
        //   have sum_i h_ii = EDF instead of collapsing to h_ii = 1).
        let mut leverage = vec![0.0_f64; m];
        if p > 0 && m > 0 {
            if self.priors.is_empty() {
                let svd = j_w.svd(true, false);
                if let Some(u) = &svd.u {
                    let s_max = svd.singular_values.iter().copied().fold(0.0_f64, f64::max);
                    let tol = s_max * 1e-13;
                    let k = svd.singular_values.len();
                    for i in 0..m {
                        let mut hii = 0.0_f64;
                        for j in 0..k {
                            if svd.singular_values[j] > tol {
                                let uij = u[(i, j)];
                                hii = uij.mul_add(uij, hii);
                            }
                        }
                        leverage[i] = hii.clamp(0.0, 1.0);
                    }
                }
            } else {
                let mut h_pen = j_w.transpose() * &j_w;
                let mut dummy_rhs = DVector::<f64>::zeros(p);
                let _ = add_priors_covariance_hessian(
                    &self.priors,
                    self.compiled.mapping(),
                    &scratch,
                    &mut h_pen,
                    &mut dummy_rhs,
                )?;
                let h_inv = sym_equilibrated_pinv(&h_pen);
                for i in 0..m {
                    let mut quad = 0.0_f64;
                    for a in 0..p {
                        let ja = j_w[(i, a)];
                        let mut s_b = 0.0_f64;
                        for b in 0..p {
                            s_b = h_inv[(a, b)].mul_add(j_w[(i, b)], s_b);
                        }
                        quad = ja.mul_add(s_b, quad);
                    }
                    leverage[i] = quad.clamp(0.0, 1.0);
                }
            }
        }

        let sigma2 = if self.scale_covar && self.objective == Objective::LeastSquares {
            self.reduced_chisq.unwrap_or(1.0).max(1e-30)
        } else {
            1.0
        };
        let sigma = sigma2.sqrt();
        let p_denom = if self.priors.is_empty() {
            (p.max(1)) as f64
        } else {
            self.effective_dof.max(1.0)
        };

        let mut studentized_residuals = vec![0.0_f64; m];
        let mut cooks_distance = vec![0.0_f64; m];
        let mut active_res = Vec::with_capacity(m);
        for i in 0..m {
            if !active[i] {
                continue;
            }
            active_res.push(r_w[i]);
            let one_minus_h = (1.0 - leverage[i]).max(1e-15);
            let sr = r_w[i] / (sigma * one_minus_h.sqrt());
            studentized_residuals[i] = sr;
            cooks_distance[i] = (sr * sr * leverage[i]) / (p_denom * one_minus_h);
        }

        // Durbin-Watson statistic.
        let sum_sq: f64 = active_res.iter().map(|&r| r * r).sum();
        let durbin_watson = if active_res.len() >= 2 && sum_sq > 0.0 {
            let num: f64 = active_res
                .windows(2)
                .map(|w| {
                    let d = w[1] - w[0];
                    d * d
                })
                .sum();
            num / sum_sq
        } else {
            2.0
        };

        // Wald-Wolfowitz runs test on signs of non-zero active residuals.
        let (runs_z, runs_p_value) = wald_wolfowitz_runs(&active_res);

        // Stephens-adjusted Anderson-Darling normality statistic A*^2.
        let anderson_darling = anderson_darling_normal(&active_res);

        Ok(FitDiagnostics {
            leverage,
            studentized_residuals,
            cooks_distance,
            durbin_watson,
            runs_z,
            runs_p_value,
            anderson_darling,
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
        writeln!(f, "    objective          = {:?}", self.objective)?;
        if self.priors.is_empty() {
            writeln!(
                f,
                "    data points        = {} (dof = {}, free = {})",
                self.n_active,
                self.dof,
                self.compiled.n_free()
            )?;
        } else {
            writeln!(
                f,
                "    data points        = {} (dof = {}, free = {}, edf = {:.2})",
                self.n_active,
                self.dof,
                self.compiled.n_free(),
                self.effective_dof
            )?;
        }
        writeln!(
            f,
            "    iterations / evals = {} iter, {} fev, {} jev",
            self.niter, self.nfev, self.njev
        )?;
        let stat_label = match self.objective {
            Objective::LeastSquares => "chi-square",
            Objective::PoissonCash => "Cash C-stat",
            Objective::PoissonWStat { .. } => "Wachter W-stat",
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
        writeln!(f, "    condition number   = {:.3e}", self.condition_number)?;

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
                writeln!(f, "    {name:<20}: {val_str:>13} +/- {se_str:<13}{status}")?;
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

fn sym_equilibrated_pinv(mat: &DMatrix<f64>) -> DMatrix<f64> {
    let p = mat.nrows();
    if p == 0 {
        return DMatrix::zeros(0, 0);
    }
    let mut d_inv = vec![1.0_f64; p];
    let mut h_scaled = mat.clone();
    for j in 0..p {
        let dj = mat[(j, j)].abs().sqrt();
        if dj > 1e-30 {
            d_inv[j] = 1.0 / dj;
        }
    }
    for a in 0..p {
        for b in 0..p {
            h_scaled[(a, b)] *= d_inv[a] * d_inv[b];
        }
    }
    let eig = h_scaled.symmetric_eigen();
    let max_ev = eig.eigenvalues.iter().copied().fold(0.0_f64, f64::max);
    let tol = max_ev * 1e-13;
    let inv_ev = DVector::from_iterator(
        p,
        eig.eigenvalues
            .iter()
            .map(|&ev| if ev > tol { 1.0 / ev } else { 0.0 }),
    );
    let mut h_inv =
        &eig.eigenvectors * DMatrix::from_diagonal(&inv_ev) * eig.eigenvectors.transpose();
    for a in 0..p {
        for b in 0..p {
            h_inv[(a, b)] *= d_inv[a] * d_inv[b];
        }
    }
    h_inv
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
    loss: Loss,
) -> Option<f64> {
    if dof == 0
        || (scale_covar && matches!(objective, Objective::LeastSquares))
        || !loss.is_linear()
        || matches!(
            objective,
            Objective::StudentT { .. } | Objective::CensoredNormal { .. }
        )
        || !chisq.is_finite()
    {
        return None;
    }
    let dist = ChiSquared::new(dof as f64).ok()?;
    // statrs evaluates `gamma_ur(k/2, x * 0.5)`, which panics when a subnormal `x` underflows to
    // `0`; the survival function is exactly `1` to double precision for such tiny statistics.
    if chisq < f64::MIN_POSITIVE {
        return Some(1.0);
    }
    Some(dist.sf(chisq).clamp(0.0, 1.0))
}

/// Exact expectation $C_e(\mu)$ and variance $C_v(\mu)$ of a single-bin Poisson
/// Cash statistic $c(k; \mu) = 2(\mu - k + k \ln(k/\mu))$ (Kaastra 2017, A&A 605, A51).
pub(crate) fn kaastra_bin_moments(mu: f64) -> (f64, f64) {
    if mu < 25.0 {
        let k_max = (mu + 12.0f64.mul_add(mu.sqrt(), 30.0)).ceil() as usize;
        let ln_mu = mu.ln();
        let mut p_k = (-mu).exp();
        let mut e1 = 0.0_f64;
        let mut e2 = 0.0_f64;
        for k in 0..=k_max {
            let kf = k as f64;
            let c_k = if k == 0 {
                2.0 * mu
            } else {
                2.0 * kf.mul_add(kf.ln() - ln_mu, mu - kf)
            };
            e1 = p_k.mul_add(c_k, e1);
            e2 = p_k.mul_add(c_k * c_k, e2);
            p_k *= mu / ((k + 1) as f64);
            if p_k < 1e-300 && kf > mu {
                break;
            }
        }
        (e1, e1.mul_add(-e1, e2).max(0.0))
    } else {
        // High-count asymptotic series (Kaastra 2017 Eq. 11 & 16), accurate to < 1e-6 for mu >= 25.
        let inv = 1.0 / mu;
        let ce = inv.mul_add(
            inv.mul_add(
                inv.mul_add(inv.mul_add(9.0 / 10.0, 19.0 / 60.0), 1.0 / 6.0),
                1.0 / 6.0,
            ),
            1.0,
        );
        let cv = inv.mul_add(inv.mul_add(inv.mul_add(4.0, 4.0 / 3.0), 2.0 / 3.0), 2.0);
        (ce, cv)
    }
}

/// Two-sided Wald–Wolfowitz runs test on the signs of non-zero residuals.
fn wald_wolfowitz_runs(res: &[f64]) -> (f64, f64) {
    let mut n_pos = 0_usize;
    let mut n_neg = 0_usize;
    let mut runs = 0_usize;
    let mut prev_pos: Option<bool> = None;

    for &r in res {
        if r == 0.0 {
            continue;
        }
        let is_pos = r > 0.0;
        if is_pos {
            n_pos += 1;
        } else {
            n_neg += 1;
        }
        if prev_pos != Some(is_pos) {
            runs += 1;
            prev_pos = Some(is_pos);
        }
    }
    if n_pos == 0 || n_neg == 0 {
        return (0.0, 1.0);
    }
    let n1 = n_pos as f64;
    let n2 = n_neg as f64;
    let n = n1 + n2;
    let mu_r = (2.0 * n1 * n2) / n + 1.0;
    let var_r = (2.0 * n1 * n2 * (2.0 * n1).mul_add(n2, -n)) / (n * n * (n - 1.0));
    if var_r <= 0.0 {
        return (0.0, 1.0);
    }
    let z = ((runs as f64) - mu_r) / var_r.sqrt();
    let p = Normal::new(0.0, 1.0)
        .map(|d| (2.0 * d.sf(z.abs())).clamp(0.0, 1.0))
        .unwrap_or(1.0);
    (z, p)
}

/// Stephens-adjusted Anderson–Darling normality statistic $A^{*2}$ for unknown mean and variance.
fn anderson_darling_normal(res: &[f64]) -> f64 {
    let n = res.len();
    if n < 3 {
        return 0.0;
    }
    let nf = n as f64;
    let mean = res.iter().sum::<f64>() / nf;
    let var = res.iter().map(|&r| (r - mean) * (r - mean)).sum::<f64>() / ((n - 1) as f64);
    if var <= 1e-30 {
        return 0.0;
    }
    let sd = var.sqrt();
    let mut z: Vec<f64> = res.iter().map(|&r| (r - mean) / sd).collect();
    z.sort_by(f64::total_cmp);

    let Ok(norm) = Normal::new(0.0, 1.0) else {
        return 0.0;
    };
    let mut s = 0.0_f64;
    for i in 0..n {
        let f_i = norm.cdf(z[i]).clamp(1e-300, 1.0 - 1e-16);
        let sf_rev = norm.sf(z[n - 1 - i]).clamp(1e-300, 1.0 - 1e-16);
        let coeff = (2 * i + 1) as f64;
        s = coeff.mul_add(f_i.ln() + sf_rev.ln(), s);
    }
    let a2 = (-nf - s / nf).max(0.0);
    a2 * (1.0 + 0.75 / nf + 2.25 / (nf * nf))
}

#[cfg(test)]
mod tests {
    use super::kaastra_bin_moments;

    /// Regression (fuzz Target 07): a subnormal `chisq` (e.g. `5e-324`) underflowed to `0` inside
    /// statrs' `ChiSquared::sf` (`x * 0.5`), whose `gamma_ur` then panicked with `XInvalid`.
    #[test]
    fn gof_p_value_subnormal_chisq_never_panics() {
        use crate::objective::{Loss, Objective};
        for chisq in [5e-324, -5e-324, f64::MIN_POSITIVE, 1e-310, 0.0, f64::MAX] {
            for dof in [1_usize, 3, 1000] {
                let p = super::compute_gof_p_value(
                    chisq,
                    dof,
                    false,
                    &Objective::PoissonCash,
                    Loss::Linear,
                )
                .expect("p-value defined");
                assert!((0.0..=1.0).contains(&p), "chisq={chisq:e} dof={dof}: p={p}");
                if chisq < 1e-300 {
                    assert!((p - 1.0).abs() < 1e-12, "chisq={chisq:e} dof={dof}: p={p}");
                }
            }
        }
    }

    #[test]
    fn f_test_subnormal_chisq_never_produces_nan() {
        use crate::models::{Constant, Linear};
        use crate::Model;

        let x = [0.0, 1.0, 2.0, 3.0, 4.0];
        let y = [1.0, 2.0, 3.0, 4.0, 5.0];
        let full_model = Model::leaf(Linear::new("l_"));
        let full_params = full_model.make_params().expect("full params");
        let mut full = full_model.fit(&full_params, &x, &y).run().expect("full fit");

        let restr_model = Model::leaf(Constant::new("c_"));
        let restr_params = restr_model.make_params().expect("restr params");
        let mut restr = restr_model
            .fit(&restr_params, &x, &y)
            .run()
            .expect("restr fit");

        for (full_chi, restr_chi, expected_p) in [
            (5e-324, 5e-324, 1.0),
            (1e-310, 1e-310, 1.0),
            (5e-324, 1.0, 0.0),
            (1e-310, 1.0, 0.0),
        ] {
            full.chisq = full_chi;
            restr.chisq = restr_chi;
            let res = full.f_test(&restr).expect("f_test");
            assert!(
                res.p_value.is_finite() && (res.p_value - expected_p).abs() < 1e-12,
                "full={full_chi:e} restr={restr_chi:e}: got {:?}",
                res
            );
            assert!(!res.f_stat.is_nan(), "f_stat must not be NaN");
        }
    }

    #[test]
    fn kaastra_bin_moments_continuous_at_asymptotic_crossover() {
        let (ce_lo, cv_lo) = kaastra_bin_moments(24.9999);
        let (ce_hi, cv_hi) = kaastra_bin_moments(25.0001);
        assert!(
            (ce_lo - ce_hi).abs() < 1e-4,
            "Kaastra C_e discontinuity at mu=25: exact={ce_lo}, asymp={ce_hi}"
        );
        assert!(
            (cv_lo - cv_hi).abs() < 1e-3,
            "Kaastra C_v discontinuity at mu=25: exact={cv_lo}, asymp={cv_hi}"
        );
    }

    #[test]
    fn test_confidence_and_prediction_bands_extreme_confidence_no_panic() {
        use crate::models::Linear;
        use crate::{FitError, Model};

        let lin = Linear::new("l_");
        let model = Model::leaf(lin);
        let params = model.make_params().expect("make_params");
        let x = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        let y = [1.1, 2.9, 5.2, 6.8, 9.1, 10.9];
        let rep = model.fit(&params, &x, &y).run().expect("fit");

        assert!(matches!(
            rep.eval_confidence_band(&x, 1.0 - f64::EPSILON),
            Err(FitError::InvalidConfig(_))
        ));
        assert!(matches!(
            rep.eval_prediction_band(&x, 1.0 - f64::EPSILON),
            Err(FitError::InvalidConfig(_))
        ));
    }
}
