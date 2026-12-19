//! Orthogonal Distance Regression (ODR / Errors-in-Variables) for fitting
//! 1D models when both $x$ and $y$ carry measurement uncertainties.
//!
//! Supports per-point $(\sigma_{x,i}, \sigma_{y,i})$ and optional $(x_i, y_i)$
//! covariance $\operatorname{cov}_{xy,i}$.
//!
//! Provides two methods:
//! - [`OdrMethod::ExactOdr`] (default): Boggs–Byrd–Schnabel (1987) exact ODR
//!   jointly optimizing $(\theta, \delta_1, \dots, \delta_m)$ via $1 \times 1$
//!   Schur-complement elimination in $O(m p^2)$ per iteration, with full $2\times 2$
//!   correlated $(x, y)$ precision, optional robust [`Loss`], and [`Prior`]s.
//! - [`OdrMethod::EffectiveVariance`]: Iterative effective-variance WLS using
//!   $\sigma_{\text{eff},i}^2 = \sigma_{y,i}^2 + (f'(x_i)\sigma_{x,i})^2 - 2 f'(x_i)\operatorname{cov}_{xy,i}$.

use std::fmt;
use std::sync::Arc;

use nalgebra::{DMatrix, DVector};

use crate::error::{FitError, Result};
use crate::expr::Model;
use crate::objective::{Loss, Objective, Weights};
use crate::params::Parameters;
use crate::prior::{
    Prior, add_priors_normal_equations, count_effective_prior_terms, eval_priors_cost,
};
use crate::report::{FitReport, TerminationReason};
use crate::solver::{CallbackAction, FitProblem, IterationCallback, IterationInfo};
use crate::solvers::TrustRegionLm;
use crate::solvers::common::{build_report, is_step_converged};
use crate::tape::{CompiledModel, EvalScratch};

/// Algorithm selection for Orthogonal Distance Regression.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum OdrMethod {
    /// Exact Boggs–Byrd–Schnabel ODR jointly optimizing parameters $\theta$ and
    /// latent $x$-shifts $\delta_i$ via $1 \times 1$ Schur elimination.
    #[default]
    ExactOdr,
    /// Iterative effective-variance WLS ($\sigma_{\text{eff},i}^2 = \sigma_{y,i}^2 + (f'(x_i)\sigma_{x,i})^2 - 2 f'(x_i)\operatorname{cov}_{xy,i}$).
    EffectiveVariance,
}

/// Converged result of an Orthogonal Distance Regression fit.
#[derive(Debug, Clone)]
pub struct OdrReport {
    /// Underlying [`FitReport<f64>`] with converged parameters, effective-variance
    /// covariance, derived quantities, and statistical diagnostics.
    pub report: FitReport<f64>,
    /// Estimated latent $x$-shifts $\hat{\delta}_i = \hat{x}_i - x_i$.
    pub delta_x: Vec<f64>,
    /// Estimated true $x$-coordinates $\hat{x}_i = x_i + \hat{\delta}_i$.
    pub x_hat: Vec<f64>,
    /// Total orthogonal chi-square $\sum_i \mathbf{e}_i^T \Sigma_i^{-1} \mathbf{e}_i$.
    pub odr_chisq: f64,
}

/// Fluent builder for Orthogonal Distance Regression (errors-in-$x$ and errors-in-$y$).
pub struct OdrBuilder<'a> {
    model: Model<f64>,
    params: &'a Parameters,
    x: &'a [f64],
    y: &'a [f64],
    sigma_x: &'a [f64],
    sigma_y: &'a [f64],
    cov_xy: Option<&'a [f64]>,
    loss: Loss,
    priors: Vec<Prior>,
    method: OdrMethod,
    max_iter: usize,
    ftol: f64,
    xtol: f64,
    gtol: f64,
    scale_covar: bool,
    callback: Option<IterationCallback>,
    record_history: bool,
}

impl fmt::Debug for OdrBuilder<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OdrBuilder")
            .field("model", &self.model)
            .field("params", &self.params)
            .field("x", &self.x)
            .field("y", &self.y)
            .field("sigma_x", &self.sigma_x)
            .field("sigma_y", &self.sigma_y)
            .field("cov_xy", &self.cov_xy)
            .field("loss", &self.loss)
            .field("priors", &self.priors)
            .field("method", &self.method)
            .field("max_iter", &self.max_iter)
            .field("ftol", &self.ftol)
            .field("xtol", &self.xtol)
            .field("gtol", &self.gtol)
            .field("scale_covar", &self.scale_covar)
            .field("has_callback", &self.callback.is_some())
            .field("record_history", &self.record_history)
            .finish()
    }
}

impl<'a> OdrBuilder<'a> {
    /// Create a new [`OdrBuilder`] for `model` with per-point uncertainties `sigma_x` and `sigma_y`.
    pub const fn new(
        model: Model<f64>,
        params: &'a Parameters,
        x: &'a [f64],
        y: &'a [f64],
        sigma_x: &'a [f64],
        sigma_y: &'a [f64],
    ) -> Self {
        Self {
            model,
            params,
            x,
            y,
            sigma_x,
            sigma_y,
            cov_xy: None,
            loss: Loss::Linear,
            priors: Vec::new(),
            method: OdrMethod::ExactOdr,
            max_iter: 200,
            ftol: 1e-10,
            xtol: 1e-10,
            gtol: 1e-10,
            scale_covar: false,
            callback: None,
            record_history: false,
        }
    }

    /// Select the ODR algorithm ([`OdrMethod::ExactOdr`] or [`OdrMethod::EffectiveVariance`]).
    pub const fn method(mut self, method: OdrMethod) -> Self {
        self.method = method;
        self
    }

    /// Supply optional per-point $(x_i, y_i)$ covariance $\operatorname{cov}_{xy,i}$
    /// (supported natively by both [`OdrMethod::ExactOdr`] and [`OdrMethod::EffectiveVariance`]).
    pub const fn cov_xy(mut self, cov_xy: &'a [f64]) -> Self {
        self.cov_xy = Some(cov_xy);
        self
    }

    /// Set the robust M-estimator [`Loss`] applied to each point's Mahalanobis squared distance
    /// (default [`Loss::Linear`]).
    pub const fn loss(mut self, loss: Loss) -> Self {
        self.loss = loss;
        self
    }

    /// Attach a Bayesian log-prior / regularization penalty.
    pub fn prior(mut self, prior: Prior) -> Self {
        self.priors.push(prior);
        self
    }

    /// Attach multiple Bayesian log-priors / regularization penalties.
    pub fn priors(mut self, priors: impl IntoIterator<Item = Prior>) -> Self {
        self.priors.extend(priors);
        self
    }

    /// Set the maximum number of outer ODR iterations (default `200`).
    pub const fn max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// Enable or disable covariance scaling by reduced $\chi^2_\nu$ (default `false`).
    pub const fn scale_covar(mut self, scale: bool) -> Self {
        self.scale_covar = scale;
        self
    }

    /// Attach a per-iteration observer / early-stopping callback.
    pub fn callback<F>(mut self, callback: F) -> Self
    where
        F: Fn(&IterationInfo) -> CallbackAction + Send + Sync + 'static,
    {
        self.callback = Some(Arc::new(callback));
        self
    }

    /// Enable or disable recording per-iteration total objective cost in
    /// `report.cost_history`.
    pub const fn record_history(mut self, enabled: bool) -> Self {
        self.record_history = enabled;
        self
    }

    /// Run Orthogonal Distance Regression and return an [`OdrReport`].
    pub fn run(self) -> Result<OdrReport> {
        let m = self.x.len();
        if self.y.len() != m {
            return Err(FitError::LengthMismatch {
                field: "y",
                expected: m,
                got: self.y.len(),
            });
        }
        if self.sigma_x.len() != m {
            return Err(FitError::LengthMismatch {
                field: "sigma_x",
                expected: m,
                got: self.sigma_x.len(),
            });
        }
        if self.sigma_y.len() != m {
            return Err(FitError::LengthMismatch {
                field: "sigma_y",
                expected: m,
                got: self.sigma_y.len(),
            });
        }
        if let Some(cxy) = self.cov_xy {
            if cxy.len() != m {
                return Err(FitError::LengthMismatch {
                    field: "cov_xy",
                    expected: m,
                    got: cxy.len(),
                });
            }
            for i in 0..m {
                if !cxy[i].is_finite() || cxy[i].abs() >= self.sigma_x[i] * self.sigma_y[i] {
                    return Err(FitError::InvalidConfig(
                        "ODR cov_xy must be finite and satisfy |cov_xy[i]| < sigma_x[i] * sigma_y[i]",
                    ));
                }
            }
        }
        if self.x.iter().any(|v| !v.is_finite()) || self.y.iter().any(|v| !v.is_finite()) {
            return Err(FitError::NonFiniteInput("x or y"));
        }
        if self.sigma_x.iter().any(|&v| !v.is_finite() || v <= 0.0)
            || self.sigma_y.iter().any(|&v| !v.is_finite() || v <= 0.0)
        {
            return Err(FitError::InvalidConfig(
                "ODR requires finite strictly positive sigma_x and sigma_y",
            ));
        }
        self.loss.validate()?;

        let compiled = self.model.compile(self.params)?;
        for prior in &self.priors {
            prior.validate(compiled.mapping())?;
        }
        let p = compiled.n_free();
        if p == 0 {
            return Err(FitError::NoFreeParameters);
        }
        let n_eff_priors = count_effective_prior_terms(&self.priors);
        if m + n_eff_priors < p {
            return Err(FitError::NotEnoughData {
                data_points: m,
                free_params: p,
            });
        }

        match self.method {
            OdrMethod::ExactOdr => self.run_exact_odr(&compiled),
            OdrMethod::EffectiveVariance => self.run_effective_variance(&compiled),
        }
    }

    fn eval_df_dx(
        compiled: &CompiledModel<f64>,
        scratch: &mut EvalScratch,
        x_cur: &[f64],
        sigma_x: &[f64],
        phi: &[f64],
        df_dx_out: &mut [f64],
    ) -> Result<()> {
        if compiled
            .eval_x_deriv(scratch, x_cur, phi, df_dx_out)
            .is_ok()
        {
            return Ok(());
        }
        // Fallback scale-aware central / one-sided finite differences when a black-box leaf
        // rejects stencil points outside a bounded domain.
        let eps = f64::EPSILON.cbrt();
        let x_min = x_cur.iter().copied().fold(f64::INFINITY, f64::min);
        let x_max = x_cur.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let span_scale = if x_min.is_finite() && x_max.is_finite() && x_max > x_min {
            (x_max - x_min) / (x_cur.len().max(1) as f64)
        } else {
            0.0
        };
        let f0 = compiled.eval(scratch, x_cur, phi)?.to_vec();
        let mut x_plus = Vec::with_capacity(x_cur.len());
        let mut x_minus = Vec::with_capacity(x_cur.len());
        let mut hs = Vec::with_capacity(x_cur.len());
        for (&xi, &sxi) in x_cur.iter().zip(sigma_x.iter()) {
            let scale = xi.abs().max(sxi).max(span_scale).max(1e-30);
            let h = eps * scale;
            hs.push(h);
            x_plus.push(xi + h);
            x_minus.push(xi - h);
        }
        let fp_res = compiled.eval(scratch, &x_plus, phi).map(<[f64]>::to_vec);
        let fm_res = compiled.eval(scratch, &x_minus, phi).map(<[f64]>::to_vec);
        match (fp_res, fm_res) {
            (Ok(fp), Ok(fm)) => {
                for i in 0..x_cur.len() {
                    df_dx_out[i] = (fp[i] - fm[i]) / (2.0 * hs[i]);
                }
                Ok(())
            }
            (Ok(fp), Err(_)) => {
                for i in 0..x_cur.len() {
                    df_dx_out[i] = (fp[i] - f0[i]) / hs[i];
                }
                Ok(())
            }
            (Err(_), Ok(fm)) => {
                for i in 0..x_cur.len() {
                    df_dx_out[i] = (f0[i] - fm[i]) / hs[i];
                }
                Ok(())
            }
            (Err(e), Err(_)) => Err(e),
        }
    }

    fn run_exact_odr(&self, compiled: &CompiledModel<f64>) -> Result<OdrReport> {
        let m = self.x.len();
        let p = compiled.n_free();
        let mut scratch = EvalScratch::new(compiled, m);

        // Per-point 2x2 precision matrix entries for (-delta_i, e_i):
        //   q_i = w_xx * delta_i^2 + 2 * s_xy * delta_i * e_i + w_yy * e_i^2
        // where s_xy = +cov_xy / det (0 when uncorrelated).
        let mut w_xx = Vec::with_capacity(m);
        let mut w_yy = Vec::with_capacity(m);
        let mut s_xy = Vec::with_capacity(m);
        for i in 0..m {
            let vx = self.sigma_x[i] * self.sigma_x[i];
            let vy = self.sigma_y[i] * self.sigma_y[i];
            let c = self.cov_xy.map_or(0.0, |v| v[i]);
            let det = vx.mul_add(vy, -(c * c));
            w_xx.push(vy / det);
            w_yy.push(vx / det);
            s_xy.push(c / det);
        }

        let mut phi = compiled.initial_phi().to_vec();
        let mut delta = vec![0.0_f64; m];
        let mut x_star = self.x.to_vec();
        let mut df_dx = vec![0.0_f64; m];
        let mut phi_try = vec![0.0_f64; p];
        let mut delta_try = vec![0.0_f64; m];
        let mut x_try = vec![0.0_f64; m];
        let mut diag_phi = vec![1.0_f64; p];

        let mut lambda = 1e-3_f64;
        let mut nu = 2.0_f64;
        let mut niter = 0_usize;
        let mut nfev = 0_usize;
        let mut njev = 0_usize;
        let mut termination = TerminationReason::MaxIterations;
        let mut cost_history = Vec::new();

        let eval_odr_data_cost = |vals: &[f64], del: &[f64]| -> (f64, f64) {
            let mut raw_chisq = 0.0_f64;
            let mut loss_sum = 0.0_f64;
            for i in 0..m {
                let e = self.y[i] - vals[i];
                let d = del[i];
                let qi = w_yy[i].mul_add(
                    e * e,
                    (2.0 * s_xy[i]).mul_add(d * e, w_xx[i] * d * d),
                );
                let qi_pos = qi.max(0.0);
                raw_chisq += qi_pos;
                loss_sum += if self.loss.is_linear() {
                    qi_pos
                } else {
                    self.loss.eval_rho_and_deriv(qi_pos).0
                };
            }
            (0.5 * loss_sum, raw_chisq)
        };

        for iter in 0..self.max_iter {
            niter = iter + 1;
            for i in 0..m {
                x_star[i] = self.x[i] + delta[i];
            }
            Self::eval_df_dx(
                compiled,
                &mut scratch,
                &x_star,
                self.sigma_x,
                &phi,
                &mut df_dx,
            )?;
            nfev += 2;
            let (vals, jac) = compiled.eval_and_jacobian(&mut scratch, &x_star, &phi)?;
            let vals_copy = vals.to_vec();
            let jac_copy = jac.to_vec();
            nfev += 1;
            njev += 1;

            let (data_cost, _) = eval_odr_data_cost(&vals_copy, &delta);
            let prior_cost = eval_priors_cost(&self.priors, compiled.mapping(), &scratch)?;
            let cost = data_cost + prior_cost;

            // Compute undamped gradient & Hessian diagonal over BOTH phi AND delta!
            let mut g_phi_raw = DVector::<f64>::zeros(p);
            let mut h_phi_diag = vec![0.0_f64; p];
            let mut g_delta_raw = vec![0.0_f64; m];
            let mut w_rho = vec![1.0_f64; m];
            let mut max_delta_cos = 0.0_f64;
            let r_norm = if cost > 1e-300 {
                (2.0 * cost).sqrt()
            } else {
                0.0
            };

            for i in 0..m {
                let e = self.y[i] - vals_copy[i];
                let d = delta[i];
                let gi = df_dx[i];
                let qi = w_yy[i]
                    .mul_add(e * e, (2.0 * s_xy[i]).mul_add(d * e, w_xx[i] * d * d))
                    .max(0.0);
                let wr = if self.loss.is_linear() {
                    1.0
                } else {
                    self.loss.eval_rho_and_deriv(qi).1.max(0.0)
                };
                w_rho[i] = wr;

                let a_i = w_yy[i].mul_add(gi, -s_xy[i]);
                let m0 = wr * w_yy[i].mul_add(gi * gi, (-2.0 * s_xy[i]).mul_add(gi, w_xx[i]));
                let rd = wr * a_i.mul_add(e, -(w_xx[i].mul_add(1.0, -(s_xy[i] * gi)) * d));
                g_delta_raw[i] = rd;

                if cost > 1e-300 && m0 > 1e-300 {
                    max_delta_cos = max_delta_cos.max(rd.abs() / (m0.sqrt() * r_norm));
                } else if rd.abs() > 0.0 && cost <= 1e-300 {
                    max_delta_cos = f64::INFINITY;
                }

                let w_eff0 = if m0 > 1e-300 {
                    wr.mul_add(w_yy[i], -((wr * wr * a_i * a_i) / m0)).max(0.0)
                } else {
                    0.0
                };
                let rhs_phi_i = wr * w_yy[i].mul_add(e, s_xy[i] * d);
                for c in 0..p {
                    let jci = jac_copy[c * m + i];
                    g_phi_raw[c] = jci.mul_add(rhs_phi_i, g_phi_raw[c]);
                    h_phi_diag[c] = w_eff0.mul_add(jci * jci, h_phi_diag[c]);
                }
            }

            // Include prior gradient & diagonal curvature in optimality check
            let mut h_prior = DMatrix::<f64>::zeros(p, p);
            let mut g_prior = DVector::<f64>::zeros(p);
            if !self.priors.is_empty() {
                add_priors_normal_equations(
                    &self.priors,
                    compiled.mapping(),
                    &scratch,
                    &mut h_prior,
                    &mut g_prior,
                )?;
                for c in 0..p {
                    g_phi_raw[c] += g_prior[c];
                    h_phi_diag[c] += h_prior[(c, c)].max(0.0);
                }
            }

            let mut max_cos = max_delta_cos;
            for j in 0..p {
                let cn = h_phi_diag[j].max(0.0).sqrt();
                diag_phi[j] = if iter == 0 {
                    if cn > 1e-30 { cn } else { 1.0 }
                } else {
                    diag_phi[j].max(cn)
                };
                if cost > 1e-300 && cn > 1e-300 {
                    max_cos = max_cos.max(g_phi_raw[j].abs() / (cn * r_norm));
                } else if g_phi_raw[j].abs() > 0.0 && cost <= 1e-300 {
                    max_cos = f64::INFINITY;
                }
            }
            if self.record_history {
                cost_history.push(cost);
            }
            if let Some(cb) = &self.callback {
                let info = IterationInfo {
                    iter: niter,
                    cost,
                    grad_norm: max_cos,
                    lambda,
                    nfev,
                };
                if cb(&info) == CallbackAction::Stop {
                    termination = TerminationReason::UserStopped;
                    break;
                }
            }
            if max_cos <= self.gtol {
                termination = TerminationReason::GradientTolerance;
                break;
            }

            let mut accepted = false;
            for _inner in 0..48 {
                if lambda > 1e16 {
                    break;
                }

                // 1x1 Schur elimination of delta_i into p x p system S * dphi = g_s
                let mut s_mat = h_prior.clone();
                let mut g_s = g_prior.clone();
                for i in 0..m {
                    let e = self.y[i] - vals_copy[i];
                    let d = delta[i];
                    let gi = df_dx[i];
                    let wr = w_rho[i];
                    let a_i = w_yy[i].mul_add(gi, -s_xy[i]);
                    let m_undamped =
                        wr * w_yy[i].mul_add(gi * gi, (-2.0 * s_xy[i]).mul_add(gi, w_xx[i]));
                    let mi = (lambda * wr).mul_add(w_xx[i], m_undamped);
                    let rd = g_delta_raw[i];
                    let w_eff = if mi > 1e-300 {
                        wr.mul_add(w_yy[i], -((wr * wr * a_i * a_i) / mi)).max(0.0)
                    } else {
                        0.0
                    };
                    let rhs_raw = wr * w_yy[i].mul_add(e, s_xy[i] * d);
                    let rhs_i = if mi > 1e-300 {
                        ((wr * a_i) / mi).mul_add(-rd, rhs_raw)
                    } else {
                        rhs_raw
                    };

                    for c in 0..p {
                        let jci = jac_copy[c * m + i];
                        g_s[c] = jci.mul_add(rhs_i, g_s[c]);
                        let jci_w = jci * w_eff;
                        for k in c..p {
                            let v = jci_w.mul_add(jac_copy[k * m + i], s_mat[(c, k)]);
                            s_mat[(c, k)] = v;
                            s_mat[(k, c)] = v;
                        }
                    }
                }
                for j in 0..p {
                    s_mat[(j, j)] = (lambda * diag_phi[j]).mul_add(diag_phi[j], s_mat[(j, j)]);
                }

                // Column-equilibrate S before SVD so mixed parameter scales are never truncated
                let mut s_eq = DMatrix::<f64>::zeros(p, p);
                let mut g_eq = DVector::<f64>::zeros(p);
                for r in 0..p {
                    let inv_dr = 1.0 / diag_phi[r];
                    g_eq[r] = g_s[r] * inv_dr;
                    for c in 0..p {
                        s_eq[(r, c)] = s_mat[(r, c)] * inv_dr / diag_phi[c];
                    }
                }
                let svd = s_eq.svd(true, true);
                let Ok(mut dphi) = svd.solve(&g_eq, 1e-14) else {
                    lambda *= nu;
                    nu *= 2.0;
                    continue;
                };
                for j in 0..p {
                    dphi[j] /= diag_phi[j];
                }

                // Back-substitute exact delta_i step
                let mut d_delta = vec![0.0_f64; m];
                for i in 0..m {
                    let gi = df_dx[i];
                    let wr = w_rho[i];
                    let a_i = w_yy[i].mul_add(gi, -s_xy[i]);
                    let m_undamped =
                        wr * w_yy[i].mul_add(gi * gi, (-2.0 * s_xy[i]).mul_add(gi, w_xx[i]));
                    let mi = (lambda * wr).mul_add(w_xx[i], m_undamped);
                    let rd = g_delta_raw[i];
                    let mut j_dphi = 0.0_f64;
                    for c in 0..p {
                        j_dphi = jac_copy[c * m + i].mul_add(dphi[c], j_dphi);
                    }
                    d_delta[i] = if mi > 1e-300 {
                        (wr * a_i).mul_add(-j_dphi, rd) / mi
                    } else {
                        0.0
                    };
                }

                if is_step_converged(dphi.as_slice(), &phi, self.xtol)
                    && is_step_converged(&d_delta, &delta, self.xtol)
                {
                    termination = TerminationReason::StepTolerance;
                    accepted = true;
                    break;
                }

                for j in 0..p {
                    phi_try[j] = phi[j] + dphi[j];
                }
                for i in 0..m {
                    delta_try[i] = delta[i] + d_delta[i];
                    x_try[i] = self.x[i] + delta_try[i];
                }

                let Ok(_) = compiled.eval(&mut scratch, &x_try, &phi_try) else {
                    lambda *= nu;
                    nu *= 2.0;
                    continue;
                };
                nfev += 1;
                let (data_try, _) = eval_odr_data_cost(&scratch.reg_vals[..m], &delta_try);
                let Ok(prior_try) = eval_priors_cost(&self.priors, compiled.mapping(), &scratch)
                else {
                    lambda *= nu;
                    nu *= 2.0;
                    continue;
                };
                let cost_try = data_try + prior_try;
                let actual_red = cost - cost_try;

                // Exact joint (dphi, d_delta) damped Gauss-Newton predicted reduction:
                //   pred_red = 0.5 * (g_phi^T dphi + g_delta^T d_delta + lambda * (||D dphi||^2 + sum wr w_xx d_delta^2))
                let mut pred_red = 0.0_f64;
                for j in 0..p {
                    let d2 = diag_phi[j] * diag_phi[j];
                    pred_red =
                        dphi[j].mul_add(lambda.mul_add(d2 * dphi[j], g_phi_raw[j]), pred_red);
                }
                for i in 0..m {
                    let d2 = w_rho[i] * w_xx[i];
                    pred_red = d_delta[i]
                        .mul_add(lambda.mul_add(d2 * d_delta[i], g_delta_raw[i]), pred_red);
                }
                pred_red *= 0.5;

                if actual_red > 0.0 && pred_red > 0.0 {
                    let rho = actual_red / pred_red;
                    phi.copy_from_slice(&phi_try);
                    delta.copy_from_slice(&delta_try);
                    let factor = (1.0 - 2.0f64.mul_add(rho, -1.0).powi(3)).max(1.0 / 3.0);
                    lambda = (lambda * factor).max(1e-15);
                    nu = 2.0;
                    accepted = true;

                    let tol_scale = cost.max(1e-30);
                    if actual_red <= self.ftol * tol_scale
                        && pred_red <= self.ftol * tol_scale
                        && rho <= 2.0
                    {
                        termination = TerminationReason::CostTolerance;
                    }
                    break;
                }

                lambda *= nu;
                nu *= 2.0;
            }

            if !accepted {
                termination = TerminationReason::Stagnated;
                break;
            }
            if termination.is_converged() {
                break;
            }
        }

        for i in 0..m {
            x_star[i] = self.x[i] + delta[i];
        }
        Self::eval_df_dx(
            compiled,
            &mut scratch,
            &x_star,
            self.sigma_x,
            &phi,
            &mut df_dx,
        )?;
        let vals_final = compiled.eval(&mut scratch, &x_star, &phi)?.to_vec();
        let (final_data_cost, odr_chisq) = eval_odr_data_cost(&vals_final, &delta);
        let final_prior_cost = eval_priors_cost(&self.priors, compiled.mapping(), &scratch)?;
        let final_obj_cost = final_data_cost + final_prior_cost;

        // Effective-variance weights at converged x_star incorporating the 2D Mahalanobis
        // robust weights `w_rho[i]` yield the exact Schur-complement Gauss-Newton Hessian!
        let mut orth_dists = Vec::with_capacity(m);
        let eff_sw: Vec<f64> = (0..m)
            .map(|i| {
                let e = self.y[i] - vals_final[i];
                let d = delta[i];
                let qi = w_yy[i]
                    .mul_add(e * e, (2.0 * s_xy[i]).mul_add(d * e, w_xx[i] * d * d))
                    .max(0.0);
                orth_dists.push(qi.sqrt());
                let wr = if self.loss.is_linear() {
                    1.0
                } else {
                    self.loss.eval_rho_and_deriv(qi).1.max(0.0)
                };
                let g = df_dx[i];
                let sx = self.sigma_x[i];
                let sy = self.sigma_y[i];
                let cxy = self.cov_xy.map_or(0.0, |c| c[i]);
                let var = (g * sx).mul_add(g * sx, (-2.0 * g).mul_add(cxy, sy * sy));
                (wr / var.max(1e-30)).sqrt()
            })
            .collect();
        // Build unscaled covariance with Loss::Linear (since 2D robust weights are folded into eff_sw),
        // then restore report.loss and scale cleanly by exact ODR variance scale.
        let eff_problem = FitProblem {
            x: &x_star,
            y: self.y,
            sqrt_weights: Some(&eff_sw),
            cov_cholesky: None,
            loss: Loss::Linear,
            objective: Objective::LeastSquares,
            priors: &self.priors,
            scale_covar: false,
            callback: None,
            record_history: false,
        };
        let mut report = build_report(
            compiled,
            &eff_problem,
            &mut scratch,
            phi.clone(),
            niter,
            nfev,
            njev,
            termination,
        )?;

        let penalized = !self.priors.is_empty();
        let eff_resid_dof = if penalized {
            ((m as f64) - report.effective_dof).max(0.0)
        } else {
            report.dof as f64
        };
        // Synchronize all ODR statistics with odr_chisq and observed x
        report.loss = self.loss;
        report.scale_covar = self.scale_covar;
        report.chisq = odr_chisq;
        report.objective_cost = 2.0 * final_obj_cost;
        report.cost_history = cost_history;
        report.reduced_chisq = (eff_resid_dof > 1e-6).then(|| odr_chisq / eff_resid_dof);
        report.p_value = crate::report::compute_gof_p_value(
            odr_chisq,
            report.dof,
            self.scale_covar,
            &Objective::LeastSquares,
            self.loss,
        );
        let mf = (m.max(1)) as f64;
        let edf = if penalized {
            report.effective_dof
        } else {
            p as f64
        };
        let safe_stat = (odr_chisq / mf).max(1e-300);
        report.aic = mf.mul_add(safe_stat.ln(), 2.0 * edf);
        report.bic = mf.mul_add(safe_stat.ln(), edf * mf.ln());
        report.aicc = if mf > edf + 1.0 + 1e-9 {
            Some(report.aic + (2.0 * edf * (edf + 1.0)) / (mf - edf - 1.0))
        } else {
            None
        };

        // Raw RSS and R^2 evaluated at observed self.x
        if let Ok(vals_obs) = compiled.eval(&mut scratch, self.x, &phi) {
            let y_mean = self.y.iter().sum::<f64>() / mf;
            let mut rss_obs = 0.0_f64;
            let mut ss_tot = 0.0_f64;
            for (&yi, &fi) in self.y.iter().zip(vals_obs.iter()) {
                let r = yi - fi;
                let dy = yi - y_mean;
                rss_obs = r.mul_add(r, rss_obs);
                ss_tot = dy.mul_add(dy, ss_tot);
            }
            report.rss = rss_obs;
            report.r_squared = if ss_tot > 0.0 {
                1.0 - rss_obs / ss_tot
            } else {
                1.0
            };
            report.adj_r_squared = if eff_resid_dof > 1e-6 && m > 1 {
                Some(1.0 - (1.0 - report.r_squared) * ((m - 1) as f64) / eff_resid_dof)
            } else {
                None
            };
        }

        if self.scale_covar && eff_resid_dof > 1e-6 {
            let s2 = if self.loss.is_linear() || m < 4 {
                odr_chisq / eff_resid_dof
            } else {
                orth_dists.sort_by(f64::total_cmp);
                let med = if m % 2 == 1 {
                    orth_dists[m / 2]
                } else {
                    0.5 * (orth_dists[m / 2 - 1] + orth_dists[m / 2])
                };
                let sigma_mad = 1.482_602_218_505_602 * med;
                let s2_mad = (sigma_mad * sigma_mad) * (m as f64) / eff_resid_dof;
                if s2_mad > 0.0 {
                    s2_mad
                } else {
                    (2.0 * final_data_cost) / eff_resid_dof
                }
            };
            let s = s2.max(0.0).sqrt();
            report.cov_phi *= s2;
            report.covariance *= s2;
            for err in report.uncertainties.values_mut() {
                *err *= s;
            }
            for dv in report.derived.values_mut() {
                dv.stderr *= s;
            }
        }

        Ok(OdrReport {
            report,
            delta_x: delta,
            x_hat: x_star,
            odr_chisq,
        })
    }

    fn run_effective_variance(&self, compiled: &CompiledModel<f64>) -> Result<OdrReport> {
        let m = self.x.len();
        let mut scratch = EvalScratch::new(compiled, m);
        let mut df_dx = vec![0.0_f64; m];
        let mut cur_params = self.params.clone();
        let mut last_report: Option<FitReport<f64>> = None;
        let max_outer = self.max_iter.clamp(1, 50);
        let mut total_niter = 0_usize;
        let mut total_nfev = 0_usize;
        let mut total_njev = 0_usize;
        let mut outer_converged = false;
        let mut cost_history = Vec::new();
        let mut user_stopped = false;

        for outer in 0..max_outer {
            let cur_compiled = self.model.compile(&cur_params)?;
            Self::eval_df_dx(
                &cur_compiled,
                &mut scratch,
                self.x,
                self.sigma_x,
                cur_compiled.initial_phi(),
                &mut df_dx,
            )?;
            total_nfev += 2;
            let eff_sigma: Vec<f64> = (0..m)
                .map(|i| {
                    let g = df_dx[i];
                    let sx = self.sigma_x[i];
                    let sy = self.sigma_y[i];
                    let cxy = self.cov_xy.map_or(0.0, |c| c[i]);
                    let var = (g * sx).mul_add(g * sx, (-2.0 * g).mul_add(cxy, sy * sy));
                    var.max(1e-30).sqrt()
                })
                .collect();

            let mut builder = self
                .model
                .fit(&cur_params, self.x, self.y)
                .weights(Weights::Sigma(eff_sigma))
                .loss(self.loss)
                .priors(self.priors.clone())
                .scale_covar(self.scale_covar)
                .record_history(self.record_history)
                .solver(TrustRegionLm::default());
            if let Some(ref cb) = self.callback {
                let cb_clone = Arc::clone(cb);
                builder = builder.callback(move |info| cb_clone(info));
            }
            let rep = builder.run()?;

            total_niter += rep.niter;
            total_nfev += rep.nfev;
            total_njev += rep.njev;
            if self.record_history {
                cost_history.extend_from_slice(&rep.cost_history);
            }
            if rep.termination == TerminationReason::UserStopped {
                user_stopped = true;
            }

            let mut max_rel_change = 0.0_f64;
            if outer > 0
                && let Some(ref prev) = last_report
            {
                for name in &rep.param_names {
                    let v1 = rep.value(name.as_str())?;
                    let v0 = prev.value(name.as_str())?;
                    max_rel_change = max_rel_change.max((v1 - v0).abs() / v1.abs().max(1.0));
                }
            }
            cur_params = rep.params.clone();
            last_report = Some(rep);
            if user_stopped {
                break;
            }
            if outer > 0 && max_rel_change <= self.xtol {
                outer_converged = true;
                break;
            }
        }

        let mut report = last_report.ok_or(FitError::NonFiniteEvaluation)?;
        report.niter = total_niter;
        report.nfev = total_nfev;
        report.njev = total_njev;
        report.cost_history = cost_history;
        if user_stopped {
            report.termination = TerminationReason::UserStopped;
        } else if max_outer > 1 && !outer_converged {
            report.termination = TerminationReason::MaxIterations;
        }
        let odr_chisq = report.chisq;
        Ok(OdrReport {
            report,
            delta_x: vec![0.0; m],
            x_hat: self.x.to_vec(),
            odr_chisq,
        })
    }
}

impl Model<f64> {
    /// Start configuring an Orthogonal Distance Regression (errors-in-$x$ and errors-in-$y$) fit.
    pub fn fit_odr<'a>(
        &self,
        params: &'a Parameters,
        x: &'a [f64],
        y: &'a [f64],
        sigma_x: &'a [f64],
        sigma_y: &'a [f64],
    ) -> OdrBuilder<'a> {
        OdrBuilder::new(self.clone(), params, x, y, sigma_x, sigma_y)
    }
}
