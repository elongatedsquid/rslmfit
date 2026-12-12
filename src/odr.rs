//! Orthogonal Distance Regression (ODR / Errors-in-Variables) for fitting
//! 1D models when **both** $x$ and $y$ carry measurement uncertainties
//! ($\sigma_{x,i} > 0, \sigma_{y,i} > 0$).
//!
//! Provides two methods:
//! - [`OdrMethod::ExactOdr`] (default): Boggs–Byrd–Schnabel (1987) exact ODR
//!   jointly optimizing $(\theta, \delta_1, \dots, \delta_m)$ via $1 \times 1$
//!   Schur-complement elimination in $O(m p^2)$ per iteration.
//! - [`OdrMethod::EffectiveVariance`]: Iterative effective-variance WLS using
//!   $\sigma_{\text{eff},i}^2 = \sigma_{y,i}^2 + (f'(x_i)\sigma_{x,i})^2 - 2 f'(x_i)\operatorname{cov}_{xy,i}$
//!   (supports optional $(x_i, y_i)$ covariance).

use nalgebra::{DMatrix, DVector};

use crate::error::{FitError, Result};
use crate::expr::Model;
use crate::objective::{Loss, Objective, Weights};
use crate::params::Parameters;
use crate::report::{FitReport, TerminationReason};
use crate::solver::FitProblem;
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
    /// Total orthogonal chi-square $\sum_i \left[\frac{(y_i - f(\hat{x}_i))^2}{\sigma_{y,i}^2} + \frac{\hat{\delta}_i^2}{\sigma_{x,i}^2}\right]$.
    pub odr_chisq: f64,
}

/// Fluent builder for Orthogonal Distance Regression (errors-in-$x$ and errors-in-$y$).
#[derive(Debug)]
pub struct OdrBuilder<'a> {
    model: Model<f64>,
    params: &'a Parameters,
    x: &'a [f64],
    y: &'a [f64],
    sigma_x: &'a [f64],
    sigma_y: &'a [f64],
    cov_xy: Option<&'a [f64]>,
    method: OdrMethod,
    max_iter: usize,
    ftol: f64,
    xtol: f64,
    gtol: f64,
    scale_covar: bool,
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
            method: OdrMethod::ExactOdr,
            max_iter: 200,
            ftol: 1e-10,
            xtol: 1e-10,
            gtol: 1e-10,
            scale_covar: false,
        }
    }

    /// Select the ODR algorithm ([`OdrMethod::ExactOdr`] or [`OdrMethod::EffectiveVariance`]).
    pub const fn method(mut self, method: OdrMethod) -> Self {
        self.method = method;
        self
    }

    /// Supply optional per-point $(x_i, y_i)$ covariance $\operatorname{cov}_{xy,i}$
    /// (automatically selects [`OdrMethod::EffectiveVariance`]).
    pub const fn cov_xy(mut self, cov_xy: &'a [f64]) -> Self {
        self.cov_xy = Some(cov_xy);
        self.method = OdrMethod::EffectiveVariance;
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
        if let Some(cxy) = self.cov_xy
            && cxy.len() != m
        {
            return Err(FitError::LengthMismatch {
                field: "cov_xy",
                expected: m,
                got: cxy.len(),
            });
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

        let compiled = self.model.compile(self.params)?;
        let p = compiled.n_free();
        if p == 0 {
            return Err(FitError::NoFreeParameters);
        }
        if m < p {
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
        phi: &[f64],
        df_dx_out: &mut [f64],
    ) -> Result<()> {
        let eps = f64::EPSILON.cbrt();
        let mut x_plus = Vec::with_capacity(x_cur.len());
        let mut x_minus = Vec::with_capacity(x_cur.len());
        let mut hs = Vec::with_capacity(x_cur.len());
        for &xi in x_cur {
            let h = eps * xi.abs().max(1.0);
            hs.push(h);
            x_plus.push(xi + h);
            x_minus.push(xi - h);
        }
        let fp = compiled.eval(scratch, &x_plus, phi)?.to_vec();
        let fm = compiled.eval(scratch, &x_minus, phi)?.to_vec();
        for i in 0..x_cur.len() {
            df_dx_out[i] = (fp[i] - fm[i]) / (2.0 * hs[i]);
        }
        Ok(())
    }

    fn run_exact_odr(&self, compiled: &CompiledModel<f64>) -> Result<OdrReport> {
        let m = self.x.len();
        let p = compiled.n_free();
        let mut scratch = EvalScratch::new(compiled, m);

        let wy: Vec<f64> = self.sigma_y.iter().map(|&s| 1.0 / (s * s)).collect();
        let wx: Vec<f64> = self.sigma_x.iter().map(|&s| 1.0 / (s * s)).collect();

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

        let eval_odr_cost = |vals: &[f64], del: &[f64]| -> f64 {
            let mut sum = 0.0_f64;
            for i in 0..m {
                let e = self.y[i] - vals[i];
                sum = wy[i].mul_add(e * e, wx[i].mul_add(del[i] * del[i], sum));
            }
            0.5 * sum
        };

        for iter in 0..self.max_iter {
            niter = iter + 1;
            for i in 0..m {
                x_star[i] = self.x[i] + delta[i];
            }
            Self::eval_df_dx(compiled, &mut scratch, &x_star, &phi, &mut df_dx)?;
            nfev += 2;
            let (vals, jac) = compiled.eval_and_jacobian(&mut scratch, &x_star, &phi)?;
            let vals_copy = vals.to_vec();
            let jac_copy = jac.to_vec();
            nfev += 1;
            njev += 1;

            let cost = eval_odr_cost(&vals_copy, &delta);

            // Compute undamped effective column norms for adaptive Moré scaling
            let mut g_phi_check = vec![0.0_f64; p];
            let mut h_diag = vec![0.0_f64; p];
            for i in 0..m {
                let e = self.y[i] - vals_copy[i];
                let gi = df_dx[i];
                let w_eff0 = (wy[i] * wx[i]) / wy[i].mul_add(gi * gi, wx[i]);
                let m0 = wy[i].mul_add(gi * gi, wx[i]);
                let rd = (wy[i] * gi).mul_add(e, -(wx[i] * delta[i]));
                let rhs_i = (wy[i] * gi / m0).mul_add(-rd, wy[i] * e);
                for c in 0..p {
                    let jci = jac_copy[c * m + i];
                    g_phi_check[c] = jci.mul_add(rhs_i, g_phi_check[c]);
                    h_diag[c] = w_eff0.mul_add(jci * jci, h_diag[c]);
                }
            }
            let r_norm = if cost > 1e-300 { (2.0 * cost).sqrt() } else { 0.0 };
            let mut max_cos = 0.0_f64;
            for j in 0..p {
                let cn = h_diag[j].max(0.0).sqrt();
                diag_phi[j] = if iter == 0 {
                    if cn > 1e-30 { cn } else { 1.0 }
                } else {
                    diag_phi[j].max(cn)
                };
                if cost > 1e-300 && cn > 1e-300 {
                    max_cos = max_cos.max(g_phi_check[j].abs() / (cn * r_norm));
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
                let mut s_mat = DMatrix::<f64>::zeros(p, p);
                let mut g_s = DVector::<f64>::zeros(p);
                for i in 0..m {
                    let e = self.y[i] - vals_copy[i];
                    let gi = df_dx[i];
                    let wx_d = (1.0 + lambda) * wx[i];
                    let mi = wy[i].mul_add(gi * gi, wx_d);
                    let w_eff = (wy[i] * wx_d) / mi;
                    let rd = (wy[i] * gi).mul_add(e, -(wx[i] * delta[i]));
                    let rhs_i = (wy[i] * gi / mi).mul_add(-rd, wy[i] * e);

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

                let svd = s_mat.svd(true, true);
                let Ok(dphi) = svd.solve(&g_s, 1e-14) else {
                    lambda *= nu;
                    nu *= 2.0;
                    continue;
                };

                // Back-substitute exact delta_i step
                let mut d_delta = vec![0.0_f64; m];
                for i in 0..m {
                    let e = self.y[i] - vals_copy[i];
                    let gi = df_dx[i];
                    let wx_d = (1.0 + lambda) * wx[i];
                    let mi = wy[i].mul_add(gi * gi, wx_d);
                    let rd = (wy[i] * gi).mul_add(e, -(wx[i] * delta[i]));
                    let mut j_dphi = 0.0_f64;
                    for c in 0..p {
                        j_dphi = jac_copy[c * m + i].mul_add(dphi[c], j_dphi);
                    }
                    d_delta[i] = (wy[i] * gi).mul_add(-j_dphi, rd) / mi;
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

                let Ok(vals_try) = compiled.eval(&mut scratch, &x_try, &phi_try) else {
                    lambda *= nu;
                    nu *= 2.0;
                    continue;
                };
                nfev += 1;
                let cost_try = eval_odr_cost(vals_try, &delta_try);
                let actual_red = cost - cost_try;

                if actual_red > 0.0 {
                    let mut pred_red = 0.0_f64;
                    for j in 0..p {
                        let d2 = (diag_phi[j] * diag_phi[j]).max(1e-60);
                        pred_red = dphi[j].mul_add(lambda.mul_add(d2 * dphi[j], g_s[j]), pred_red);
                    }
                    pred_red = (0.5 * pred_red).max(actual_red * 0.5);
                    let rho = actual_red / pred_red;
                    phi.copy_from_slice(&phi_try);
                    delta.copy_from_slice(&delta_try);
                    let factor = (1.0 - 2.0f64.mul_add(rho, -1.0).powi(3)).max(1.0 / 3.0);
                    lambda = (lambda * factor).max(1e-15);
                    nu = 2.0;
                    accepted = true;

                    let tol_scale = cost.max(1e-30);
                    if actual_red <= self.ftol * tol_scale && rho <= 2.0 {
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
        Self::eval_df_dx(compiled, &mut scratch, &x_star, &phi, &mut df_dx)?;
        let vals_final = compiled.eval(&mut scratch, &x_star, &phi)?.to_vec();
        let odr_chisq = 2.0 * eval_odr_cost(&vals_final, &delta);

        // Effective-variance weights at converged x_star yield the exact Schur-complement covariance
        let eff_sw: Vec<f64> = (0..m)
            .map(|i| {
                let var = (self.sigma_x[i] * df_dx[i]).mul_add(
                    self.sigma_x[i] * df_dx[i],
                    self.sigma_y[i] * self.sigma_y[i],
                );
                1.0 / var.max(1e-30).sqrt()
            })
            .collect();
        let eff_problem = FitProblem {
            x: &x_star,
            y: self.y,
            sqrt_weights: Some(&eff_sw),
            cov_cholesky: None,
            loss: Loss::Linear,
            objective: Objective::LeastSquares,
            priors: &[],
            scale_covar: self.scale_covar,
        };
        let mut report = build_report(
            compiled,
            &eff_problem,
            &mut scratch,
            phi,
            niter,
            nfev,
            njev,
            termination,
        )?;
        report.chisq = odr_chisq;
        report.reduced_chisq = (report.dof > 0).then(|| odr_chisq / (report.dof as f64));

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

        for outer in 0..self.max_iter.min(25) {
            let cur_compiled = self.model.compile(&cur_params)?;
            Self::eval_df_dx(
                &cur_compiled,
                &mut scratch,
                self.x,
                cur_compiled.initial_phi(),
                &mut df_dx,
            )?;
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

            let rep = self
                .model
                .fit(&cur_params, self.x, self.y)
                .weights(Weights::Sigma(eff_sigma))
                .scale_covar(self.scale_covar)
                .solver(TrustRegionLm::default())
                .run()?;

            let mut max_rel_change = 0.0_f64;
            if outer > 0
                && let Some(ref prev) = last_report
            {
                for name in &rep.param_names {
                    let v1 = rep.value(name.as_str())?;
                    let v0 = prev.value(name.as_str())?;
                    max_rel_change =
                        max_rel_change.max((v1 - v0).abs() / v1.abs().max(1.0));
                }
            }
            cur_params = rep.params.clone();
            last_report = Some(rep);
            if outer > 0 && max_rel_change <= self.xtol {
                break;
            }
        }

        let report = last_report.ok_or(FitError::NonFiniteEvaluation)?;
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
