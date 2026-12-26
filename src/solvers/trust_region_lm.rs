//! Production-grade Trust-Region Levenberg-Marquardt solver (`TrustRegionLm`).
//!
//! Features:
//! - Dedicated unweighted OLS fast path (zero weight multiplications)
//! - Weighted least squares & Triggs robust M-estimator losses
//! - Adaptive Moré diagonal column scaling $D_j = \max(D_j, \|J_{\cdot j}\|_2)$
//! - Column-equilibrated SVD step solve & Moore-Penrose covariance
//! - Nielsen continuous damping update $\lambda \leftarrow \lambda \max(1/3, 1 - (2\rho - 1)^3)$
//! - Optional Transtrum–Sethna Geodesic Acceleration via exact [`Jet2`](crate::autodiff::Jet2)
//!   and optional Broyden rank-1 quasi-Newton Jacobian reuse
//!
//! ## References
//! - Transtrum, M. K., & Sethna, J. P. (2012). *"Improvements to the Levenberg-Marquardt
//!   algorithm for nonlinear least-squares minimization."* arXiv:1201.5885
//!   (<https://doi.org/10.48550/arXiv.1201.5885>).

use std::fmt;
use std::sync::Arc;

use nalgebra::{DMatrix, DVector};

use crate::error::{FitError, Result};
use crate::objective::Objective;
use crate::params::{BoundTransform, ParamMapping, ParamRole};
use crate::prior::{Prior, count_effective_prior_terms};
use crate::report::{FitReport, TerminationReason};
use crate::solver::{CallbackAction, FitProblem, IterationInfo, Solver};
pub use crate::solver::IterationCallback;
use crate::solvers::PoissonFisher;
use crate::solvers::common::{
    MoreSorensenFactor, TrustRegionScale, TrustRegionStep, add_priors_to_normal_eqs,
    assemble_normal_equations, assemble_problem_weighted_system, build_report, eval_problem_cost,
    is_step_converged, prior_row_count, priors_are_quadratic,
};
use crate::tape::{CompiledModel, EvalScratch};

/// Minimum fraction of the current distance to a finite bound that one step must preserve.
const BOUNDARY_STEP_ETA: f64 = 0.1;

/// Trust-Region Levenberg-Marquardt optimizer.
#[derive(Clone)]
pub struct TrustRegionLm {
    /// Maximum number of outer Levenberg-Marquardt iterations (default `300`).
    pub max_iter: usize,
    /// Relative cost change stopping tolerance (default `1e-10`).
    pub ftol: f64,
    /// Relative parameter step stopping tolerance (default `1e-10`).
    pub xtol: f64,
    /// Scaled gradient cosine-norm stopping tolerance (default `1e-10`).
    pub gtol: f64,
    /// Initial damping parameter $\lambda_0$ (default `1e-3`).
    pub initial_lambda: f64,
    /// Maximum allowed damping parameter before reporting [`TerminationReason::Stagnated`] (default `1e16`).
    pub max_lambda: f64,
    /// Enable Transtrum–Sethna 2nd-order Geodesic Acceleration (default `true`).
    pub geodesic_acceleration: bool,
    /// Maximum allowed ratio $\|a\|_2 / \|v\|_2$ for geodesic acceleration.
    pub max_accel_ratio: f64,
    /// Solve damped steps directly via thin QR on the augmented Jacobian
    /// $\begin{bmatrix} J_w D^{-1} \\ \sqrt{\lambda} I \end{bmatrix}$ instead of forming
    /// normal equations $J^T W J$ (avoids squaring the condition number; default `true`).
    pub qr_step: bool,
    /// Enable Dennis–Gay–Welsch (`NL2SOL`) secant residual-curvature augmentation
    /// $S_k \approx \sum_i r_i \nabla^2 f_i$ for large-residual problems (default `false`).
    pub large_residual: bool,
    /// Enable Transtrum–Sethna (2012, Section IV.A) Broyden rank-1 Jacobian updates
    /// on high-agreement steps ($\rho \ge 0.5$), reducing full Jacobian evaluations
    /// on expensive forward models while certifying convergence with an exact Jacobian
    /// (default `false`).
    pub broyden_updates: bool,
    /// Record per-iteration total objective cost in [`FitReport::cost_history`] (default `false`).
    pub record_history: bool,
    /// Diagonal variable-scaling policy (default [`TrustRegionScale::Jacobian`]).
    pub scale: TrustRegionScale,
    /// Trust-region step strategy (default [`TrustRegionStep::NielsenDamping`]).
    pub step_strategy: TrustRegionStep,
    /// Optional explicit initial trust-region radius $\Delta_0$ for [`TrustRegionStep::MoreSorensen`].
    /// When `None`, initialized automatically to $\max(\|D \phi_0\|_2, 1.0)$.
    pub initial_radius: Option<f64>,
    pub(crate) callback: Option<IterationCallback>,
}

impl fmt::Debug for TrustRegionLm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TrustRegionLm")
            .field("max_iter", &self.max_iter)
            .field("ftol", &self.ftol)
            .field("xtol", &self.xtol)
            .field("gtol", &self.gtol)
            .field("initial_lambda", &self.initial_lambda)
            .field("max_lambda", &self.max_lambda)
            .field("geodesic_acceleration", &self.geodesic_acceleration)
            .field("max_accel_ratio", &self.max_accel_ratio)
            .field("qr_step", &self.qr_step)
            .field("large_residual", &self.large_residual)
            .field("broyden_updates", &self.broyden_updates)
            .field("record_history", &self.record_history)
            .field("scale", &self.scale)
            .field("step_strategy", &self.step_strategy)
            .field("initial_radius", &self.initial_radius)
            .field("has_callback", &self.callback.is_some())
            .finish()
    }
}

impl Default for TrustRegionLm {
    fn default() -> Self {
        Self {
            max_iter: 300,
            ftol: 1e-10,
            xtol: 1e-10,
            gtol: 1e-10,
            initial_lambda: 1e-3,
            max_lambda: 1e16,
            geodesic_acceleration: true,
            max_accel_ratio: 0.75,
            qr_step: true,
            large_residual: false,
            broyden_updates: false,
            record_history: false,
            scale: TrustRegionScale::Jacobian,
            step_strategy: TrustRegionStep::NielsenDamping,
            initial_radius: None,
            callback: None,
        }
    }
}

impl TrustRegionLm {
    /// Set the maximum number of outer Levenberg-Marquardt iterations.
    pub const fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// Set the relative cost (`ftol`), step (`xtol`), and gradient (`gtol`) stopping tolerances.
    pub const fn with_tolerances(mut self, ftol: f64, xtol: f64, gtol: f64) -> Self {
        self.ftol = ftol;
        self.xtol = xtol;
        self.gtol = gtol;
        self
    }

    /// Enable or disable Transtrum–Sethna second-order geodesic acceleration.
    pub const fn with_geodesic_acceleration(mut self, enabled: bool) -> Self {
        self.geodesic_acceleration = enabled;
        self
    }

    /// Enable or disable direct thin-QR augmented-Jacobian step solves.
    pub const fn with_qr_step(mut self, enabled: bool) -> Self {
        self.qr_step = enabled;
        self
    }

    /// Enable or disable Dennis–Gay–Welsch (`NL2SOL`) large-residual curvature augmentation.
    pub const fn with_large_residual(mut self, enabled: bool) -> Self {
        self.large_residual = enabled;
        self
    }

    /// Enable or disable Transtrum–Sethna (2012) Broyden rank-1 Jacobian reuse on
    /// high-agreement steps ($\rho \ge 0.5$).
    pub const fn with_broyden_updates(mut self, enabled: bool) -> Self {
        self.broyden_updates = enabled;
        self
    }

    /// Enable or disable recording the objective cost at each outer iteration in
    /// [`FitReport::cost_history`].
    pub const fn with_record_history(mut self, enabled: bool) -> Self {
        self.record_history = enabled;
        self
    }

    /// Set the diagonal variable-scaling policy ([`TrustRegionScale::Jacobian`] or [`TrustRegionScale::Isotropic`]).
    pub const fn with_scale(mut self, scale: TrustRegionScale) -> Self {
        self.scale = scale;
        self
    }

    /// Set the trust-region step computation strategy ([`TrustRegionStep::NielsenDamping`] or [`TrustRegionStep::MoreSorensen`]).
    pub const fn with_step_strategy(mut self, step_strategy: TrustRegionStep) -> Self {
        self.step_strategy = step_strategy;
        self
    }

    /// Set an explicit initial trust-region radius $\Delta_0 > 0$ for [`TrustRegionStep::MoreSorensen`].
    pub const fn with_initial_radius(mut self, radius: f64) -> Self {
        self.initial_radius = Some(radius);
        self
    }

    /// Attach a per-iteration observer / early-stopping callback.
    pub fn with_callback<F>(mut self, callback: F) -> Self
    where
        F: Fn(&IterationInfo) -> CallbackAction + Send + Sync + 'static,
    {
        self.callback = Some(Arc::new(callback));
        self
    }

    /// Run LM starting from an explicit latent vector `initial_phi` (used by
    /// `GlobalThenLocal` polish and `VarPro`).
    pub(crate) fn solve_from_phi<X: Copy + Send + Sync + 'static>(
        &self,
        compiled: &CompiledModel<X>,
        problem: &FitProblem<'_, X>,
        scratch: &mut EvalScratch,
        initial_phi: &[f64],
    ) -> Result<FitReport<X>> {
        if matches!(
            problem.objective,
            Objective::PoissonCash | Objective::PoissonWStat { .. }
        ) && problem.priors.is_empty()
            && !self.broyden_updates
        {
            let mut pf_prob = problem.clone();
            pf_prob.record_history = self.record_history || problem.record_history;
            if let Some(ref s_cb) = self.callback {
                let s_cb = Arc::clone(s_cb);
                let p_cb = problem.callback.clone();
                pf_prob.callback = Some(Arc::new(move |info| {
                    if s_cb(info) == CallbackAction::Stop {
                        return CallbackAction::Stop;
                    }
                    if let Some(ref pcb) = p_cb
                        && pcb(info) == CallbackAction::Stop
                    {
                        return CallbackAction::Stop;
                    }
                    CallbackAction::Continue
                }));
            }
            return PoissonFisher {
                max_iter: self.max_iter,
                ftol: self.ftol,
                xtol: self.xtol,
                gtol: self.gtol,
                initial_lambda: self.initial_lambda,
                max_lambda: self.max_lambda,
            }
            .solve_from_phi(compiled, &pf_prob, scratch, initial_phi);
        }

        let m = problem.x.len();
        let p = compiled.n_free();
        if p == 0 {
            return Err(FitError::NoFreeParameters);
        }
        let quad_priors = priors_are_quadratic(problem.priors);
        let n_prior_rows = if quad_priors {
            prior_row_count(problem.priors)
        } else {
            0
        };
        let n_eff_priors = count_effective_prior_terms(problem.priors);
        if m + n_eff_priors < p {
            return Err(FitError::NotEnoughData {
                data_points: m,
                free_params: p,
            });
        }
        let do_history = self.record_history || problem.record_history;
        let prior_zero_d2 = priors_have_zero_latent_d2(problem.priors, compiled.mapping());

        let mut phi = initial_phi.to_vec();
        let mut phi_try = vec![0.0_f64; p];
        let mut diag_scale = vec![0.0_f64; p];
        let mut phys_scale = vec![0.0_f64; p];
        let mut dtheta_dphi = vec![1.0_f64; p];
        let mut h_mat = DMatrix::<f64>::zeros(p, p);
        let mut a_mat = DMatrix::<f64>::zeros(p, p);
        let mut grad = DVector::<f64>::zeros(p);
        let mut scaled_grad = DVector::<f64>::zeros(p);
        let mut rhs_a = DVector::<f64>::zeros(p);

        // Direct QR augmented-Jacobian workspace (avoids squaring condition number).
        // Only valid when all priors are quadratic (Gaussian / SmoothnessL2).
        let n_rows = m + n_prior_rows;
        let use_qr = quad_priors
            && ((self.qr_step && !self.large_residual)
                || problem.cov_cholesky.is_some()
                || !matches!(problem.objective, Objective::LeastSquares));
        let needs_jw = use_qr
            || problem.cov_cholesky.is_some()
            || !matches!(problem.objective, Objective::LeastSquares);
        let mut jw_mat = if needs_jw {
            DMatrix::<f64>::zeros(n_rows, p)
        } else {
            DMatrix::<f64>::zeros(0, 0)
        };
        let mut rw_vec = if needs_jw {
            DVector::<f64>::zeros(n_rows)
        } else {
            DVector::<f64>::zeros(0)
        };
        let mut aug_mat = if use_qr {
            DMatrix::<f64>::zeros(n_rows + p, p)
        } else {
            DMatrix::<f64>::zeros(0, 0)
        };
        let mut aug_rhs = if use_qr {
            DVector::<f64>::zeros(n_rows + p)
        } else {
            DVector::<f64>::zeros(0)
        };
        let mut qt_rhs = if use_qr {
            DVector::<f64>::zeros(n_rows + p)
        } else {
            DVector::<f64>::zeros(0)
        };
        let mut v_step = DVector::<f64>::zeros(p);
        let mut a_step_buf = DVector::<f64>::zeros(p);
        let mut dphi = DVector::<f64>::zeros(p);

        // Optional Dennis-Gay-Welsch (NL2SOL) residual-curvature matrix S_k
        let mut s_curv = DMatrix::<f64>::zeros(p, p);
        let mut prev_phi: Option<Vec<f64>> = None;
        let mut prev_jac: Vec<f64> = Vec::new();
        let mut prev_grad = DVector::<f64>::zeros(p);

        let mut lambda = self.initial_lambda;
        let mut nu = 2.0_f64;
        let mut delta: Option<f64> = self
            .initial_radius
            .filter(|r| r.is_finite() && *r > 0.0);
        let mut jw_scaled = if self.step_strategy == TrustRegionStep::MoreSorensen && use_qr {
            DMatrix::<f64>::zeros(n_rows, p)
        } else {
            DMatrix::<f64>::zeros(0, 0)
        };
        let ms_geodesic_eligible = self.geodesic_acceleration
            && !self.large_residual
            && use_qr
            && problem.objective == Objective::LeastSquares
            && problem.loss.is_linear()
            && prior_zero_d2;
        let mut ra_vec =
            if self.step_strategy == TrustRegionStep::MoreSorensen && ms_geodesic_eligible {
                DVector::<f64>::zeros(n_rows)
            } else {
                DVector::<f64>::zeros(0)
            };
        let mut niter = 0_usize;
        let mut nfev = 0_usize;
        let mut njev = 0_usize;
        let mut termination = TerminationReason::MaxIterations;
        let mut cost_history = Vec::new();
        let mut broyden_vals: Vec<f64> = Vec::new();
        let mut broyden_jac: Vec<f64> = Vec::new();
        let mut broyden_streak = 0_usize;
        let n_total = compiled.n_total_params();

        for iter in 0..self.max_iter {
            niter = iter + 1;

            let used_broyden = self.broyden_updates && broyden_streak > 0;
            if used_broyden {
                scratch.reg_vals[..m].copy_from_slice(&broyden_vals);
                scratch.reg_jacs[..m * p].copy_from_slice(&broyden_jac);
                compiled.mapping.decode_values_and_jacobian(
                    &phi,
                    &mut scratch.theta[..n_total],
                    &mut scratch.m_jac[..n_total * p],
                    &mut scratch.tie_dual[..compiled.mapping.max_tie_arity.max(1)],
                );
            } else {
                let _ = compiled.eval_and_jacobian(scratch, problem.x, &phi)?;
                nfev += 1;
                njev += 1;
                if self.broyden_updates {
                    broyden_vals.clear();
                    broyden_vals.extend_from_slice(&scratch.reg_vals[..m]);
                    broyden_jac.clear();
                    broyden_jac.extend_from_slice(&scratch.reg_jacs[..m * p]);
                }
            }
            let vals = &scratch.reg_vals[..m];
            let jac = &scratch.reg_jacs[..m * p];
            compiled
                .mapping()
                .latent_jacobian_diag(&phi, &mut dtheta_dphi);

            let (cost, g_cos) = if use_qr {
                let c = assemble_problem_weighted_system(
                    vals,
                    jac,
                    problem,
                    compiled,
                    scratch,
                    &mut jw_mat,
                    &mut rw_vec,
                )?;
                grad = jw_mat.transpose() * &rw_vec;
                let r_norm = if c > 1e-300 { (2.0 * c).sqrt() } else { 0.0 };
                let mut max_cos = 0.0_f64;
                for j in 0..p {
                    let col_norm = jw_mat.column(j).norm();
                    match self.scale {
                        TrustRegionScale::Isotropic => {
                            diag_scale[j] = 1.0;
                        }
                        TrustRegionScale::Jacobian => {
                            // Moré monotone scaling tracked in physical units and mapped to latent
                            // coordinates with current `d theta / d phi`, so approaching a finite bound
                            // does not freeze the parameter via stale interior column norms.
                            let jac_j = dtheta_dphi[j];
                            let phys = if jac_j > 1e-300 {
                                col_norm / jac_j
                            } else {
                                0.0
                            };
                            if iter == 0 || phys_scale[j] <= 0.0 {
                                phys_scale[j] = if phys > 1e-30 { phys } else { 1.0 };
                            } else if phys > 1e-30 {
                                phys_scale[j] = phys_scale[j].max(phys).min(phys * 1e6);
                            }
                            let d = phys_scale[j] * jac_j;
                            diag_scale[j] = if d.is_finite() && d > 1e-30 {
                                d
                            } else if col_norm > 1e-30 {
                                col_norm
                            } else {
                                1.0
                            };
                        }
                    }
                    if c > 1e-300
                        && col_norm > 1e-300
                        && !compiled
                            .mapping()
                            .is_free_active_bound_kkt(j, phi[j], grad[j])
                    {
                        max_cos = max_cos.max(grad[j].abs() / (col_norm * r_norm));
                    }
                }
                (c, max_cos)
            } else {
                let mut c = if problem.cov_cholesky.is_some()
                    || !matches!(problem.objective, Objective::LeastSquares)
                {
                    let no_prior_problem = FitProblem {
                        priors: &[],
                        ..problem.clone()
                    };
                    let c_data = assemble_problem_weighted_system(
                        vals,
                        jac,
                        &no_prior_problem,
                        compiled,
                        scratch,
                        &mut jw_mat,
                        &mut rw_vec,
                    )?;
                    h_mat = jw_mat.transpose() * &jw_mat;
                    grad = jw_mat.transpose() * &rw_vec;
                    c_data
                } else {
                    assemble_normal_equations(
                        vals,
                        jac,
                        problem.y,
                        problem.sqrt_weights,
                        problem.loss,
                        &mut h_mat,
                        &mut grad,
                    )
                };
                let data_grad = if self.large_residual {
                    Some(grad.clone())
                } else {
                    None
                };
                if !problem.priors.is_empty() {
                    c += add_priors_to_normal_eqs(
                        problem.priors,
                        compiled,
                        scratch,
                        &mut h_mat,
                        &mut grad,
                    )?;
                }
                if self.large_residual {
                    if let Some(ref p_prev) = prev_phi {
                        // DGW / NL2SOL secant update for S_k ~ sum_i r_i * Hess(f_i)
                        let s_vec = DVector::from_iterator(
                            p,
                            (0..p).map(|j| phi[j] - p_prev[j]),
                        );
                        // y_sharp = (J_k - J_{k-1})^T W r_k = J_{k-1}^T W r_k - data_grad_k
                        let mut j_prev_tr = DVector::<f64>::zeros(p);
                        for i in 0..m {
                            let swi = problem.sqrt_weights.map_or(1.0, |sw| sw[i]);
                            let r = swi * (problem.y[i] - vals[i]);
                            let (_, rho_p) = problem.loss.eval_rho_and_deriv(r * r);
                            let wr = swi * swi * rho_p * (problem.y[i] - vals[i]);
                            for c_idx in 0..p {
                                j_prev_tr[c_idx] += prev_jac[c_idx * m + i] * wr;
                            }
                        }
                        let y_sharp = &j_prev_tr - data_grad.as_ref().unwrap_or(&grad);
                        let y_full = &prev_grad - &grad; // nabla E_k - nabla E_{k-1}
                        let s_dot_y_sharp = s_vec.dot(&y_sharp);
                        let s_dot_s_s = s_vec.dot(&(&s_curv * &s_vec));
                        if s_dot_s_s.abs() > 1e-30 && s_dot_y_sharp.is_finite() {
                            let tau = (s_dot_y_sharp / s_dot_s_s).clamp(0.0, 1.0);
                            s_curv *= tau;
                        }
                        let denom = s_vec.dot(&y_full);
                        if denom > 1e-14 * s_vec.norm() * y_full.norm() {
                            let v = &y_sharp - &s_curv * &s_vec;
                            let alpha_dgw = v.dot(&s_vec) / (denom * denom);
                            for r in 0..p {
                                for c_idx in 0..p {
                                    let num = y_full[r] * v[c_idx] + v[r] * y_full[c_idx];
                                    s_curv[(r, c_idx)] +=
                                        (alpha_dgw * y_full[r]) * -y_full[c_idx] + num / denom;
                                }
                            }
                        }
                    }
                    prev_phi = Some(phi.clone());
                    prev_jac.clear();
                    prev_jac.extend_from_slice(jac);
                    prev_grad.copy_from(&grad);
                }

                let r_norm = if c > 1e-300 { (2.0 * c).sqrt() } else { 0.0 };
                let mut gc = 0.0_f64;
                for j in 0..p {
                    let col_norm = h_mat[(j, j)].max(0.0).sqrt();
                    match self.scale {
                        TrustRegionScale::Isotropic => {
                            diag_scale[j] = 1.0;
                        }
                        TrustRegionScale::Jacobian => {
                            let jac_j = dtheta_dphi[j];
                            let phys = if jac_j > 1e-300 {
                                col_norm / jac_j
                            } else {
                                0.0
                            };
                            if iter == 0 || phys_scale[j] <= 0.0 {
                                phys_scale[j] = if phys > 1e-30 { phys } else { 1.0 };
                            } else if phys > 1e-30 {
                                phys_scale[j] = phys_scale[j].max(phys).min(phys * 1e6);
                            }
                            let d = phys_scale[j] * jac_j;
                            diag_scale[j] = if d.is_finite() && d > 1e-30 {
                                d
                            } else if col_norm > 1e-30 {
                                col_norm
                            } else {
                                1.0
                            };
                        }
                    }
                    if c > 1e-300
                        && col_norm > 1e-300
                        && !compiled
                            .mapping()
                            .is_free_active_bound_kkt(j, phi[j], grad[j])
                    {
                        gc = gc.max(grad[j].abs() / (col_norm * r_norm));
                    }
                }
                (c, gc)
            };

            if do_history {
                cost_history.push(cost);
            }
            if self.callback.is_some() || problem.callback.is_some() {
                let info = IterationInfo {
                    iter: niter,
                    cost,
                    grad_norm: g_cos,
                    lambda,
                    nfev,
                };
                if let Some(cb) = &self.callback
                    && cb(&info) == CallbackAction::Stop
                {
                    termination = TerminationReason::UserStopped;
                    break;
                }
                if let Some(cb) = &problem.callback
                    && cb(&info) == CallbackAction::Stop
                {
                    termination = TerminationReason::UserStopped;
                    break;
                }
            }

            if g_cos <= self.gtol {
                if used_broyden {
                    // Refresh with an exact Jacobian before certifying GradientTolerance.
                    broyden_streak = 0;
                    let _ = compiled.eval_and_jacobian(scratch, problem.x, &phi)?;
                    nfev += 1;
                    njev += 1;
                    broyden_vals.clear();
                    broyden_vals.extend_from_slice(&scratch.reg_vals[..m]);
                    broyden_jac.clear();
                    broyden_jac.extend_from_slice(&scratch.reg_jacs[..m * p]);
                    continue;
                }
                termination = TerminationReason::GradientTolerance;
                break;
            }

            for j in 0..p {
                scaled_grad[j] = grad[j] / diag_scale[j];
            }

            let mut accepted = false;
            if self.step_strategy == TrustRegionStep::MoreSorensen {
                let cur_delta = delta.get_or_insert_with(|| {
                    let phi_norm = (0..p)
                        .map(|j| (diag_scale[j] * phi[j]).powi(2))
                        .sum::<f64>()
                        .sqrt();
                    if phi_norm.is_finite() && phi_norm > 0.0 {
                        phi_norm
                    } else {
                        1.0
                    }
                });

                let mut has_bound_curv = false;
                let mut bound_curvs = vec![0.0_f64; p];
                for j in 0..p {
                    let cur_ratio = compiled.mapping().free_bound_curvature_ratio(j, phi[j]);
                    let bc = (-grad[j] * cur_ratio).max(0.0)
                        / (diag_scale[j] * diag_scale[j]).max(1e-60);
                    if bc > 0.0 {
                        has_bound_curv = true;
                        bound_curvs[j] = bc;
                    }
                }

                let factor = if use_qr && !has_bound_curv {
                    for c in 0..p {
                        let inv_dc = 1.0 / diag_scale[c];
                        for i in 0..n_rows {
                            jw_scaled[(i, c)] = jw_mat[(i, c)] * inv_dc;
                        }
                    }
                    MoreSorensenFactor::from_svd(&jw_scaled, &rw_vec)
                } else {
                    if use_qr {
                        h_mat = jw_mat.transpose() * &jw_mat;
                    }
                    for r in 0..p {
                        let inv_dr = 1.0 / diag_scale[r];
                        for c in 0..p {
                            let h_rc = if self.large_residual {
                                h_mat[(r, c)] + s_curv[(r, c)]
                            } else {
                                h_mat[(r, c)]
                            };
                            a_mat[(r, c)] = h_rc * inv_dr / diag_scale[c];
                        }
                        a_mat[(r, r)] += bound_curvs[r];
                    }
                    MoreSorensenFactor::from_symmetric(&a_mat, &scaled_grad)
                }
                .ok_or(FitError::NonFiniteEvaluation)?;

                for _inner in 0..64 {
                    if !cur_delta.is_finite() || *cur_delta <= 1e-30 {
                        break;
                    }
                    let ms = factor.solve(*cur_delta);
                    for j in 0..p {
                        dphi[j] = ms.step[j] / diag_scale[j];
                    }

                    let mut used_geodesic = false;
                    if ms_geodesic_eligible && ms.on_boundary && !used_broyden {
                        let v_norm = ms.step.norm();
                        if v_norm > 0.0
                            && let Ok(Some(_)) = compiled.eval_directional_d2(
                                scratch,
                                problem.x,
                                &phi,
                                dphi.as_slice(),
                            )
                        {
                            nfev += 1;
                            let f_vv = &scratch.fd_plus[..m];
                            let rhs_ok = if let Some(l) = problem.cov_cholesky {
                                let fvv_vec = DVector::from_column_slice(f_vv);
                                l.solve_lower_triangular(&fvv_vec).is_some_and(|z_vv| {
                                    for i in 0..m {
                                        ra_vec[i] = -0.5 * z_vv[i];
                                    }
                                    true
                                })
                            } else {
                                for i in 0..m {
                                    let swi = problem.sqrt_weights.map_or(1.0, |sw| sw[i]);
                                    ra_vec[i] = -0.5 * swi * f_vv[i];
                                }
                                true
                            };
                            if rhs_ok {
                                for i in m..n_rows {
                                    ra_vec[i] = 0.0;
                                }
                                let a_scaled = if !has_bound_curv {
                                    factor.solve_damped_residual(ms.alpha_norm, &ra_vec)
                                } else {
                                    rhs_a.gemv_tr(1.0, &jw_mat, &ra_vec, 0.0);
                                    for j in 0..p {
                                        rhs_a[j] /= diag_scale[j];
                                    }
                                    factor.solve_damped_rhs(ms.alpha_norm, &rhs_a)
                                };
                                if let Some(a_s) = a_scaled {
                                    let a_norm = a_s.norm();
                                    if a_norm.is_finite()
                                        && a_norm <= self.max_accel_ratio * v_norm
                                    {
                                        for j in 0..p {
                                            dphi[j] += a_s[j] / diag_scale[j];
                                        }
                                        used_geodesic = true;
                                    }
                                }
                            }
                        }
                    }

                    let truncated = compiled.mapping().clip_step_to_boundary(
                        &phi,
                        dphi.as_mut_slice(),
                        BOUNDARY_STEP_ETA,
                    );

                    if is_step_converged(dphi.as_slice(), &phi, self.xtol) {
                        termination = TerminationReason::StepTolerance;
                        accepted = true;
                        break;
                    }

                    for j in 0..p {
                        phi_try[j] = phi[j] + dphi[j];
                    }

                    let s_scaled_norm = if truncated {
                        (0..p)
                            .map(|j| (diag_scale[j] * dphi[j]).powi(2))
                            .sum::<f64>()
                            .sqrt()
                    } else {
                        ms.step.norm()
                    };

                    let Ok(_) = compiled.eval(scratch, problem.x, &phi_try) else {
                        *cur_delta = (0.25 * cur_delta.min(s_scaled_norm.max(1e-30))).max(1e-30);
                        continue;
                    };
                    nfev += 1;

                    let Ok(cost_try) =
                        eval_problem_cost(&scratch.reg_vals[..m], problem, compiled, scratch)
                    else {
                        *cur_delta = (0.25 * cur_delta.min(s_scaled_norm.max(1e-30))).max(1e-30);
                        continue;
                    };
                    let actual_red = cost - cost_try;

                    let pred_red = if used_geodesic && !truncated && ms.pred_red > 0.0 {
                        ms.pred_red
                    } else {
                        let g_dot_d: f64 = (0..p).map(|j| grad[j] * dphi[j]).sum();
                        let j_d_sq = if use_qr {
                            let jd = &jw_mat * &dphi;
                            jd.norm_squared()
                        } else {
                            let hd = &h_mat * &dphi;
                            dphi.dot(&hd)
                        };
                        let mut pr = g_dot_d - 0.5 * j_d_sq;
                        if pr <= 0.0 && g_dot_d > 0.0 {
                            pr = 0.5 * g_dot_d;
                        }
                        pr
                    };

                    if actual_red > 0.0 && pred_red > 0.0 {
                        let rho = actual_red / pred_red;
                        phi.copy_from_slice(&phi_try);
                        if rho < 0.25 {
                            *cur_delta = (0.25 * s_scaled_norm).max(1e-30);
                        } else if rho > 0.75 && ms.on_boundary {
                            *cur_delta = cur_delta.max(2.0 * s_scaled_norm).min(1e100);
                        }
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

                    *cur_delta = (0.25 * cur_delta.min(s_scaled_norm.max(1e-30))).max(1e-30);
                }
            } else {
            for _inner in 0..64 {
                if lambda > self.max_lambda {
                    break;
                }

                let has_a_step = if use_qr {
                    let sqrt_lam = lambda.sqrt();
                    for c in 0..p {
                        let inv_dc = 1.0 / diag_scale[c];
                        for i in 0..n_rows {
                            aug_mat[(i, c)] = jw_mat[(i, c)] * inv_dc;
                        }
                        let cur_ratio = compiled.mapping().free_bound_curvature_ratio(c, phi[c]);
                        let bound_curv = (-grad[c] * cur_ratio).max(0.0)
                            / (diag_scale[c] * diag_scale[c]).max(1e-60);
                        let diag_damp = (lambda + bound_curv).sqrt().max(sqrt_lam);
                        for r in 0..p {
                            aug_mat[(n_rows + r, c)] = if r == c { diag_damp } else { 0.0 };
                        }
                    }
                    for i in 0..n_rows {
                        aug_rhs[i] = rw_vec[i];
                    }
                    for r in 0..p {
                        aug_rhs[n_rows + r] = 0.0;
                    }

                    let qr = aug_mat.clone().qr();
                    let r_tri = qr.r();
                    qt_rhs.copy_from(&aug_rhs);
                    qr.q_tr_mul(&mut qt_rhs);
                    v_step.copy_from(&qt_rhs.rows(0, p));
                    if !r_tri.rows(0, p).solve_upper_triangular_mut(&mut v_step)
                        || !v_step.iter().all(|x| x.is_finite())
                    {
                        lambda *= nu;
                        nu *= 2.0;
                        continue;
                    }
                    for j in 0..p {
                        v_step[j] /= diag_scale[j];
                    }

                    let mut got_a = false;
                    if self.geodesic_acceleration
                        && !used_broyden
                        && problem.objective == Objective::LeastSquares
                        && problem.loss.is_linear()
                        && prior_zero_d2
                        && let Ok(Some(_)) =
                            compiled.eval_directional_d2(scratch, problem.x, &phi, v_step.as_slice())
                    {
                        nfev += 1;
                        let f_vv = &scratch.fd_plus[..m];
                        let rhs_ok = if let Some(l) = problem.cov_cholesky {
                            let fvv_vec = DVector::from_column_slice(f_vv);
                            l.solve_lower_triangular(&fvv_vec).is_some_and(|z_vv| {
                                for i in 0..m {
                                    aug_rhs[i] = -0.5 * z_vv[i];
                                }
                                true
                            })
                        } else {
                            for i in 0..m {
                                let swi = problem.sqrt_weights.map_or(1.0, |sw| sw[i]);
                                aug_rhs[i] = -0.5 * swi * f_vv[i];
                            }
                            true
                        };
                        if rhs_ok {
                            for r in 0..(n_rows - m + p) {
                                aug_rhs[m + r] = 0.0;
                            }
                            qr.q_tr_mul(&mut aug_rhs);
                            a_step_buf.copy_from(&aug_rhs.rows(0, p));
                            if r_tri.rows(0, p).solve_upper_triangular_mut(&mut a_step_buf) {
                                for j in 0..p {
                                    a_step_buf[j] /= diag_scale[j];
                                }
                                got_a = true;
                            }
                        }
                    }
                    got_a
                } else {
                    for r in 0..p {
                        let inv_dr = 1.0 / diag_scale[r];
                        for c in 0..p {
                            let h_rc = if self.large_residual {
                                h_mat[(r, c)] + s_curv[(r, c)]
                            } else {
                                h_mat[(r, c)]
                            };
                            a_mat[(r, c)] = h_rc * inv_dr / diag_scale[c];
                        }
                        let cur_ratio = compiled.mapping().free_bound_curvature_ratio(r, phi[r]);
                        let bound_curv = (-grad[r] * cur_ratio).max(0.0)
                            / (diag_scale[r] * diag_scale[r]).max(1e-60);
                        a_mat[(r, r)] += lambda + bound_curv;
                    }

                    if !a_mat.iter().all(|v| v.is_finite()) {
                        return Err(FitError::NonFiniteEvaluation);
                    }
                    let svd = a_mat.clone().svd(true, true);
                    let Ok(v_hat) = svd.solve(&scaled_grad, 1e-14) else {
                        lambda *= nu;
                        nu *= 2.0;
                        continue;
                    };
                    v_step.copy_from(&v_hat);
                    for j in 0..p {
                        v_step[j] /= diag_scale[j];
                    }

                    // If large_residual curvature caused non-descent, fall back to pure Gauss-Newton
                    if self.large_residual && v_step.dot(&grad) <= 0.0 {
                        for r in 0..p {
                            let inv_dr = 1.0 / diag_scale[r];
                            for c in 0..p {
                                a_mat[(r, c)] = h_mat[(r, c)] * inv_dr / diag_scale[c];
                            }
                            let cur_ratio = compiled.mapping().free_bound_curvature_ratio(r, phi[r]);
                        let bound_curv = (-grad[r] * cur_ratio).max(0.0)
                            / (diag_scale[r] * diag_scale[r]).max(1e-60);
                        a_mat[(r, r)] += lambda + bound_curv;
                        }
                        if !a_mat.iter().all(|v| v.is_finite()) {
                            return Err(FitError::NonFiniteEvaluation);
                        }
                        let svd_gn = a_mat.clone().svd(true, true);
                        let Ok(v_gn) = svd_gn.solve(&scaled_grad, 1e-14) else {
                            lambda *= nu;
                            nu *= 2.0;
                            continue;
                        };
                        v_step.copy_from(&v_gn);
                        for j in 0..p {
                            v_step[j] /= diag_scale[j];
                        }
                    }

                    let mut got_a = false;
                    if self.geodesic_acceleration
                        && !used_broyden
                        && !self.large_residual
                        && problem.objective == Objective::LeastSquares
                        && problem.loss.is_linear()
                        && prior_zero_d2
                        && let Ok(Some(_)) =
                            compiled.eval_directional_d2(scratch, problem.x, &phi, v_step.as_slice())
                    {
                        nfev += 1;
                        let f_vv = &scratch.fd_plus[..m];
                        rhs_a.fill(0.0);
                        let rhs_ok = if let Some(l) = problem.cov_cholesky {
                            let fvv_vec = DVector::from_column_slice(f_vv);
                            l.solve_lower_triangular(&fvv_vec).is_some_and(|z_vv| {
                                for c in 0..p {
                                    let mut dot = 0.0;
                                    for i in 0..m {
                                        dot += jw_mat[(i, c)] * z_vv[i];
                                    }
                                    rhs_a[c] = (-0.5 * dot) / diag_scale[c];
                                }
                                true
                            })
                        } else {
                            let jac_ref = &scratch.reg_jacs[..m * p];
                            match problem.sqrt_weights {
                                None => {
                                    for c in 0..p {
                                        let col = &jac_ref[c * m..(c + 1) * m];
                                        let mut dot = 0.0;
                                        for (&jci, &fvvi) in col.iter().zip(f_vv.iter()) {
                                            dot += jci * fvvi;
                                        }
                                        rhs_a[c] = (-0.5 * dot) / diag_scale[c];
                                    }
                                }
                                Some(sw) => {
                                    for c in 0..p {
                                        let col = &jac_ref[c * m..(c + 1) * m];
                                        let mut dot = 0.0;
                                        for ((&jci, &fvvi), &swi) in
                                            col.iter().zip(f_vv.iter()).zip(sw.iter())
                                        {
                                            dot += (jci * swi) * fvvi * swi;
                                        }
                                        rhs_a[c] = (-0.5 * dot) / diag_scale[c];
                                    }
                                }
                            }
                            true
                        };
                        if rhs_ok
                            && let Ok(a_hat) = svd.solve(&rhs_a, 1e-14)
                        {
                            a_step_buf.copy_from(&a_hat);
                            for j in 0..p {
                                a_step_buf[j] /= diag_scale[j];
                            }
                            got_a = true;
                        }
                    }
                    got_a
                };

                dphi.copy_from(&v_step);
                if has_a_step {
                    // Scale-invariant trust-region metric gate ||D a||_2 / ||D v||_2 <= max_accel_ratio
                    // (Transtrum & Sethna 2012, Eq. 15).
                    let mut dv_sq = 0.0_f64;
                    let mut da_sq = 0.0_f64;
                    for j in 0..p {
                        let dv = diag_scale[j] * v_step[j];
                        let da = diag_scale[j] * a_step_buf[j];
                        dv_sq += dv * dv;
                        da_sq += da * da;
                    }
                    let v_norm = dv_sq.sqrt();
                    let a_norm = da_sq.sqrt();
                    if v_norm > 0.0
                        && a_norm.is_finite()
                        && (a_norm / v_norm) <= self.max_accel_ratio
                    {
                        dphi += &a_step_buf;
                    }
                }

                // Fraction-to-the-boundary: never jump into the saturated tail of a bound
                // transform, where d theta / d phi underflows and the parameter is lost.
                let truncated = compiled.mapping().clip_step_to_boundary(
                    &phi,
                    dphi.as_mut_slice(),
                    BOUNDARY_STEP_ETA,
                );

                if is_step_converged(dphi.as_slice(), &phi, self.xtol) {
                    termination = TerminationReason::StepTolerance;
                    accepted = true;
                    break;
                }

                for j in 0..p {
                    phi_try[j] = phi[j] + dphi[j];
                }

                let Ok(_) = compiled.eval(scratch, problem.x, &phi_try) else {
                    lambda *= nu;
                    nu *= 2.0;
                    continue;
                };
                nfev += 1;

                let Ok(cost_try) =
                    eval_problem_cost(&scratch.reg_vals[..m], problem, compiled, scratch)
                else {
                    lambda *= nu;
                    nu *= 2.0;
                    continue;
                };
                let actual_red = cost - cost_try;

                // Evaluate trust-region predicted reduction: on unclipped steps use the
                // Gauss-Newton velocity `v_step` (strictly positive whenever grad != 0); on
                // boundary-clipped steps evaluate the exact quadratic reduction along `dphi`.
                let mut pred_red = 0.0_f64;
                if truncated {
                    let g_dot_d: f64 = (0..p).map(|j| grad[j] * dphi[j]).sum();
                    let j_d_sq = if use_qr {
                        let jd = &jw_mat * &dphi;
                        jd.norm_squared()
                    } else {
                        let hd = &h_mat * &dphi;
                        dphi.dot(&hd)
                    };
                    pred_red = g_dot_d - 0.5 * j_d_sq;
                    if pred_red <= 0.0 && g_dot_d > 0.0 {
                        pred_red = 0.5 * g_dot_d;
                    }
                } else {
                    for j in 0..p {
                        let d2 = (diag_scale[j] * diag_scale[j]).max(1e-60);
                        pred_red += v_step[j] * (lambda * d2 * v_step[j] + grad[j]);
                    }
                    pred_red *= 0.5;
                }

                if actual_red > 0.0 && pred_red > 0.0 {
                    let rho = actual_red / pred_red;
                    if self.broyden_updates {
                        let step_norm_sq: f64 = dphi.iter().map(|&v| v * v).sum();
                        if rho >= 0.5 && broyden_streak + 1 < p && step_norm_sq > 1e-30 {
                            // Rank-1 Broyden update: J_new = J_old + ((df - J_old * dphi) * dphi^T) / ||dphi||^2
                            let new_vals = &scratch.reg_vals[..m];
                            for i in 0..m {
                                let df_i = new_vals[i] - broyden_vals[i];
                                let mut j_dphi_i = 0.0_f64;
                                for c in 0..p {
                                    j_dphi_i += broyden_jac[c * m + i] * dphi[c];
                                }
                                let resid_i = (df_i - j_dphi_i) / step_norm_sq;
                                for c in 0..p {
                                    broyden_jac[c * m + i] += resid_i * dphi[c];
                                }
                            }
                            broyden_vals.copy_from_slice(new_vals);
                            broyden_streak += 1;
                        } else {
                            broyden_streak = 0;
                        }
                    }
                    phi.copy_from_slice(&phi_try);

                    let factor = (1.0 - (2.0f64 * rho - 1.0).powi(3)).max(1.0 / 3.0);
                    lambda = (lambda * factor).max(1e-30);
                    nu = 2.0;
                    accepted = true;

                    let tol_scale = cost.max(1e-30);
                    if actual_red <= self.ftol * tol_scale
                        && pred_red <= self.ftol * tol_scale
                        && rho <= 2.0
                    {
                        if used_broyden {
                            broyden_streak = 0;
                        } else {
                            termination = TerminationReason::CostTolerance;
                        }
                    }
                    break;
                }

                // Rejected step: force an exact Jacobian refresh if we were on a Broyden iterate.
                if used_broyden {
                    broyden_streak = 0;
                }
                lambda *= nu;
                nu *= 2.0;
            }
            }

            if !accepted {
                termination = TerminationReason::Stagnated;
                break;
            }
            if termination.is_converged() {
                break;
            }
        }

        let mut report = build_report(
            compiled,
            problem,
            scratch,
            phi,
            niter,
            nfev,
            njev,
            termination,
        )?;
        report.cost_history = cost_history;
        Ok(report)
    }
}

impl<X: Copy + Send + Sync + 'static> Solver<X> for TrustRegionLm {
    fn solve(
        &self,
        compiled: &CompiledModel<X>,
        problem: &FitProblem<'_, X>,
        scratch: &mut EvalScratch,
    ) -> Result<FitReport<X>> {
        self.solve_from_phi(compiled, problem, scratch, compiled.initial_phi())
    }
}

/// Returns `true` when `priors` are quadratic and reference only unconstrained free/fixed
/// parameters, so their pseudo-residuals are strictly affine in latent $\phi$ ($e''_{vv} = 0$).
fn priors_have_zero_latent_d2(priors: &[Prior], mapping: &ParamMapping) -> bool {
    if priors.is_empty() {
        return true;
    }
    if !priors_are_quadratic(priors) {
        return false;
    }
    let is_affine_param = |name: &str| -> bool {
        let Some(idx) = mapping.index_of(name) else {
            return false;
        };
        matches!(
            mapping.roles[idx],
            ParamRole::Fixed(_)
                | ParamRole::Free {
                    transform: BoundTransform::Unconstrained,
                    ..
                }
        )
    };
    priors.iter().all(|pr| match pr {
        Prior::Gaussian { param, .. } | Prior::HalfNormal { param, .. } => is_affine_param(param),
        Prior::SmoothnessL2 { params, .. } | Prior::SmoothnessGrid2D { params, .. } => {
            params.iter().all(|n| is_affine_param(n))
        }
        _ => false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::Linear;
    use crate::{Model, Weights};

    #[test]
    fn trust_region_lm_converges_cleanly_at_active_box_and_onesided_bounds() {
        // True line: y = 2.0 * x + 1.0; force slope <= 0.5 (active upper bound) and
        // intercept >= 2.0 (active lower bound) so both bounds are strictly active.
        let x = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        let y: Vec<f64> = x.iter().map(|&xi| 2.0 * xi + 1.0).collect();

        // 1. Box bounds on both parameters
        let line = Linear::new("b_");
        let model = Model::leaf(line.clone());
        let mut params = model.make_params().unwrap();
        params.set(line.slope(), 0.2).unwrap().bounds(-5.0, 0.5).unwrap();
        params
            .set(line.intercept(), 3.0)
            .unwrap()
            .bounds(2.0, 20.0)
            .unwrap();
        let rep = model
            .fit(&params, &x, &y)
            .weights(Weights::Unweighted)
            .solver(TrustRegionLm::default())
            .run()
            .unwrap();
        assert!(
            rep.converged(),
            "expected convergence at active box bound, got {:?}",
            rep.termination
        );
        assert!((rep.value(line.slope()).unwrap() - 0.5).abs() < 1e-6);
        assert!(rep.at_boundary.iter().any(|n| n == line.slope().as_str()));

        // 2. One-sided upper bound on slope
        let mut params_one = model.make_params().unwrap();
        params_one.set(line.slope(), 0.2).unwrap().max(0.5).unwrap();
        params_one.set(line.intercept(), 0.0).unwrap();
        let rep_one = model
            .fit(&params_one, &x, &y)
            .weights(Weights::Unweighted)
            .solver(TrustRegionLm::default())
            .run()
            .unwrap();
        assert!(
            rep_one.converged(),
            "expected convergence at active one-sided bound, got {:?}",
            rep_one.termination
        );
        assert!((rep_one.value(line.slope()).unwrap() - 0.5).abs() < 1e-6);
        assert!(
            rep_one
                .at_boundary
                .iter()
                .any(|n| n == line.slope().as_str())
        );
    }

    #[test]
    fn trust_region_lm_converges_on_large_residual_active_bound_brown_dennis() {
        use crate::{ParamLinearity, ParamSpec, dual_component};

        // Brown-Dennis (MGH #16) with active lower bound x1 >= 0 (RSS* ~ 2.1096e5).
        // Physical-unit More scaling prevents latent bijection saturation from freezing x1.
        let comp = dual_component!(
            "bd_",
            "BrownDennis",
            [
                ParamSpec::new("x1", 25.0, ParamLinearity::Nonlinear),
                ParamSpec::new("x2", 5.0, ParamLinearity::Nonlinear),
                ParamSpec::new("x3", -5.0, ParamLinearity::Nonlinear),
                ParamSpec::new("x4", -1.0, ParamLinearity::Nonlinear),
            ],
            |x: f64, p| {
                let t = (x + 1.0) / 5.0;
                let a = p[0] + p[1] * S::constant(t) - S::constant(t.exp());
                let b = p[2] + p[3] * S::constant(t.sin()) - S::constant(t.cos());
                a * a + b * b
            }
        );
        let model = Model::leaf(comp.clone());
        let mut params = model.make_params().unwrap();
        params
            .set(comp.param("x1"), 25.0)
            .unwrap()
            .bounds(0.0, 50.0)
            .unwrap();
        params
            .set(comp.param("x2"), 5.0)
            .unwrap()
            .bounds(-50.0, 50.0)
            .unwrap();
        params
            .set(comp.param("x3"), -5.0)
            .unwrap()
            .bounds(-50.0, 50.0)
            .unwrap();
        params
            .set(comp.param("x4"), -1.0)
            .unwrap()
            .bounds(-50.0, 50.0)
            .unwrap();
        let x: Vec<f64> = (0..20).map(|i| i as f64).collect();
        let y = vec![0.0; 20];

        let rep = model
            .fit(&params, &x, &y)
            .weights(Weights::Unweighted)
            .solver(TrustRegionLm::default().with_max_iter(1000))
            .run()
            .unwrap();
        assert!(
            rep.converged(),
            "expected convergence on bounded Brown-Dennis, got {:?} (niter={}, rss={:e})",
            rep.termination,
            rep.niter,
            rep.rss
        );
        assert!(
            rep.rss <= 2.11e5,
            "expected constrained optimum rss <= 2.11e5, got {:e}",
            rep.rss
        );
        assert!(
            rep.at_boundary.iter().any(|n| n == "bd_x1"),
            "expected bd_x1 active at lower bound, got {:?}",
            rep.at_boundary
        );
    }

    #[test]
    fn trust_region_lm_more_sorensen_solves_chebyquad_10x_and_bounded_brown_dennis() {
        use crate::{ParamLinearity, ParamSpec, dual_component};

        // 1. Chebyquad[10x] with MoreSorensen + Isotropic
        let cheby = dual_component!(
            "cq_",
            "Chebyquad8",
            [
                ParamSpec::new("x1", 10.0 / 9.0, ParamLinearity::Nonlinear),
                ParamSpec::new("x2", 20.0 / 9.0, ParamLinearity::Nonlinear),
                ParamSpec::new("x3", 30.0 / 9.0, ParamLinearity::Nonlinear),
                ParamSpec::new("x4", 40.0 / 9.0, ParamLinearity::Nonlinear),
                ParamSpec::new("x5", 50.0 / 9.0, ParamLinearity::Nonlinear),
                ParamSpec::new("x6", 60.0 / 9.0, ParamLinearity::Nonlinear),
                ParamSpec::new("x7", 70.0 / 9.0, ParamLinearity::Nonlinear),
                ParamSpec::new("x8", 80.0 / 9.0, ParamLinearity::Nonlinear),
            ],
            |x: f64, p| {
                let deg = (x as usize) + 1;
                let mut sum = S::constant(0.0);
                for &pj in p {
                    let z = S::constant(2.0) * pj - S::constant(1.0);
                    let mut t_prev = S::constant(1.0);
                    let mut t_curr = z;
                    for _ in 1..deg {
                        let next = S::constant(2.0) * z * t_curr - t_prev;
                        t_prev = t_curr;
                        t_curr = next;
                    }
                    sum += t_curr;
                }
                let integral = if deg.is_multiple_of(2) {
                    -1.0 / ((deg * deg - 1) as f64)
                } else {
                    0.0
                };
                sum / S::constant(8.0) - S::constant(integral)
            }
        );
        let cheby_model = Model::leaf(cheby);
        let cheby_params = cheby_model.make_params().unwrap();
        let cx: Vec<f64> = (0..8).map(|i| i as f64).collect();
        let cy = vec![0.0; 8];
        let crep = cheby_model
            .fit(&cheby_params, &cx, &cy)
            .weights(Weights::Unweighted)
            .solver(
                TrustRegionLm::default()
                    .with_step_strategy(TrustRegionStep::MoreSorensen)
                    .with_scale(TrustRegionScale::Isotropic)
                    .with_max_iter(500),
            )
            .run()
            .unwrap();
        assert!(crep.converged(), "LM MoreSorensen Chebyquad[10x] failed: {:?}", crep.termination);
        assert!((crep.rss - 3.516_873_725_68e-3).abs() < 1e-6, "rss={:e}", crep.rss);

        // 2. Bounded Brown-Dennis with MoreSorensen + Jacobian
        let bd = dual_component!(
            "bd_",
            "BrownDennis",
            [
                ParamSpec::new("x1", 25.0, ParamLinearity::Nonlinear),
                ParamSpec::new("x2", 5.0, ParamLinearity::Nonlinear),
                ParamSpec::new("x3", -5.0, ParamLinearity::Nonlinear),
                ParamSpec::new("x4", -1.0, ParamLinearity::Nonlinear),
            ],
            |x: f64, p| {
                let t = (x + 1.0) / 5.0;
                let a = p[0] + p[1] * S::constant(t) - S::constant(t.exp());
                let b = p[2] + p[3] * S::constant(t.sin()) - S::constant(t.cos());
                a * a + b * b
            }
        );
        let bd_model = Model::leaf(bd.clone());
        let mut bd_params = bd_model.make_params().unwrap();
        bd_params.set(bd.param("x1"), 25.0).unwrap().bounds(0.0, 50.0).unwrap();
        bd_params.set(bd.param("x2"), 5.0).unwrap().bounds(-50.0, 50.0).unwrap();
        bd_params.set(bd.param("x3"), -5.0).unwrap().bounds(-50.0, 50.0).unwrap();
        bd_params.set(bd.param("x4"), -1.0).unwrap().bounds(-50.0, 50.0).unwrap();
        let bx: Vec<f64> = (0..20).map(|i| i as f64).collect();
        let by = vec![0.0; 20];
        let brep = bd_model
            .fit(&bd_params, &bx, &by)
            .weights(Weights::Unweighted)
            .solver(
                TrustRegionLm::default()
                    .with_step_strategy(TrustRegionStep::MoreSorensen)
                    .with_max_iter(1000),
            )
            .run()
            .unwrap();
        assert!(brep.converged(), "LM MoreSorensen BrownDennis failed: {:?}", brep.termination);
        assert!(brep.rss <= 2.11e5, "rss={:e}", brep.rss);
        assert!(brep.at_boundary.iter().any(|n| n == "bd_x1"));
    }
}
