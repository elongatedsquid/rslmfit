//! Adaptive Regularization with Cubics (`CubicRegularization`, Cartis–Gould–Toint 2011) solver.
//!
//! Minimizes the regularized cubic model
//! $m_k(p) = E_k - g_k^T p + \frac{1}{2} p^T H_k p + \frac{\sigma_k}{3} \|p\|_2^3$
//! at each iteration via an exact 1D cubic secular equation supporting indefinite
//! Hessians (including the hard case at strict saddle points). Optional Dennis–Gay–Welsch
//! (`NL2SOL`) residual-curvature updates supply second-order curvature for large-residual
//! problems while retaining fast Gauss–Newton local convergence.
//!
//! ## References
//! - Cartis, C., Gould, N. I. M., & Toint, P. L. (2011). *"Adaptive cubic regularisation
//!   methods for unconstrained optimization. Part I: motivation, convergence and numerical
//!   results."* Math. Program. 127(2), 245–295 (<https://doi.org/10.1007/s10107-009-0286-5>).

use nalgebra::{DMatrix, DVector};

use crate::error::{FitError, Result};
use crate::objective::Objective;
use crate::prior::count_effective_prior_terms;
use crate::report::{FitReport, TerminationReason};
use crate::solver::{CallbackAction, FitProblem, IterationInfo, Solver};
use crate::solvers::common::{
    MoreSorensenFactor, TrustRegionScale, add_priors_to_normal_eqs, assemble_normal_equations,
    assemble_problem_weighted_system, build_report, eval_problem_cost, is_step_converged,
    prior_row_count, priors_are_quadratic,
};
use crate::tape::{CompiledModel, EvalScratch};

/// Minimum fraction of current distance to a finite bound preserved per step.
const BOUNDARY_STEP_ETA: f64 = 0.1;

/// Adaptive Regularization with Cubics (`ARC`, Cartis–Gould–Toint 2011) nonlinear optimizer.
#[derive(Debug, Clone)]
pub struct CubicRegularization {
    /// Maximum number of outer ARC iterations (default `300`).
    pub max_iter: usize,
    /// Relative cost change stopping tolerance (default `1e-10`).
    pub ftol: f64,
    /// Relative parameter step stopping tolerance (default `1e-10`).
    pub xtol: f64,
    /// Scaled gradient cosine-norm stopping tolerance (default `1e-10`).
    pub gtol: f64,
    /// Initial cubic regularization weight $\sigma_0 > 0$ (default `1.0`).
    pub initial_sigma: f64,
    /// Minimum allowed cubic regularization weight $\sigma_{\min} > 0$ (default `1e-12`).
    pub min_sigma: f64,
    /// Maximum allowed cubic regularization weight before reporting [`TerminationReason::Stagnated`] (default `1e16`).
    pub max_sigma: f64,
    /// Diagonal variable-scaling policy (default [`TrustRegionScale::Jacobian`]).
    pub scale: TrustRegionScale,
    /// Enable Dennis–Gay–Welsch (`NL2SOL`) secant residual-curvature augmentation $S_k$
    /// so `Arc` can exploit indefinite second-order curvature on large-residual problems
    /// and escape saddle points (default `false`).
    pub large_residual: bool,
}

impl Default for CubicRegularization {
    fn default() -> Self {
        Self {
            max_iter: 300,
            ftol: 1e-10,
            xtol: 1e-10,
            gtol: 1e-10,
            initial_sigma: 1.0,
            min_sigma: 1e-12,
            max_sigma: 1e16,
            scale: TrustRegionScale::Jacobian,
            large_residual: false,
        }
    }
}

impl CubicRegularization {
    /// Set the maximum number of outer ARC iterations.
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

    /// Set the initial cubic regularization weight $\sigma_0 > 0$.
    pub const fn with_initial_sigma(mut self, sigma: f64) -> Self {
        self.initial_sigma = sigma;
        self
    }

    /// Set the diagonal variable-scaling policy ([`TrustRegionScale::Jacobian`] or [`TrustRegionScale::Isotropic`]).
    pub const fn with_scale(mut self, scale: TrustRegionScale) -> Self {
        self.scale = scale;
        self
    }

    /// Enable or disable Dennis–Gay–Welsch (`NL2SOL`) secant residual-curvature augmentation.
    pub const fn with_large_residual(mut self, enabled: bool) -> Self {
        self.large_residual = enabled;
        self
    }
}

impl<X: Copy + Send + Sync + 'static> Solver<X> for CubicRegularization {
    fn solve(
        &self,
        compiled: &CompiledModel<X>,
        problem: &FitProblem<'_, X>,
        scratch: &mut EvalScratch,
    ) -> Result<FitReport<X>> {
        let m = problem.x.len();
        let p = compiled.n_free();
        if p == 0 {
            return Err(FitError::NoFreeParameters);
        }
        let n_eff_priors = count_effective_prior_terms(problem.priors);
        if m + n_eff_priors < p {
            return Err(FitError::NotEnoughData {
                data_points: m,
                free_params: p,
            });
        }

        let quad_priors = priors_are_quadratic(problem.priors);
        let n_prior_rows = if quad_priors {
            prior_row_count(problem.priors)
        } else {
            0
        };
        let n_rows = m + n_prior_rows;
        let use_jw = quad_priors
            || problem.cov_cholesky.is_some()
            || !matches!(problem.objective, Objective::LeastSquares);

        let mut phi = compiled.initial_phi().to_vec();
        let mut phi_try = vec![0.0_f64; p];
        let mut diag_scale = vec![1.0_f64; p];
        let mut phys_scale = vec![0.0_f64; p];
        let mut dtheta_dphi = vec![1.0_f64; p];
        let mut jw_mat = if use_jw {
            DMatrix::<f64>::zeros(n_rows, p)
        } else {
            DMatrix::<f64>::zeros(0, 0)
        };
        let mut rw_vec = if use_jw {
            DVector::<f64>::zeros(n_rows)
        } else {
            DVector::<f64>::zeros(0)
        };
        let mut h_mat = DMatrix::<f64>::zeros(p, p);
        let mut h_scaled = DMatrix::<f64>::zeros(p, p);
        let mut grad = DVector::<f64>::zeros(p);
        let mut scaled_grad = DVector::<f64>::zeros(p);
        let mut dphi = DVector::<f64>::zeros(p);
        let mut hd_buf = DVector::<f64>::zeros(p);

        // Optional DGW (NL2SOL) residual-curvature matrix S_k and reusable scratch vectors
        let mut s_curv = DMatrix::<f64>::zeros(p, p);
        let mut has_prev_dgw = false;
        let mut prev_phi = vec![0.0_f64; p];
        let mut prev_jac: Vec<f64> = Vec::new();
        let mut prev_grad = DVector::<f64>::zeros(p);
        let mut data_grad_buf = DVector::<f64>::zeros(p);
        let mut s_vec = DVector::<f64>::zeros(p);
        let mut j_prev_tr = DVector::<f64>::zeros(p);
        let mut y_sharp = DVector::<f64>::zeros(p);
        let mut y_full = DVector::<f64>::zeros(p);
        let mut s_curv_s = DVector::<f64>::zeros(p);
        let mut v_buf = DVector::<f64>::zeros(p);

        let mut sigma = if self.initial_sigma.is_finite() && self.initial_sigma > 0.0 {
            self.initial_sigma
        } else {
            1.0
        };
        let min_sigma = self.min_sigma.clamp(1e-30, 1.0);
        let max_sigma = self.max_sigma.max(1e6);

        let mut niter = 0_usize;
        let mut nfev = 0_usize;
        let mut njev = 0_usize;
        let mut init_grad_norm: Option<f64> = None;
        let mut termination = TerminationReason::MaxIterations;
        let mut cost_history = Vec::new();

        for iter in 0..self.max_iter {
            niter = iter + 1;

            let _ = compiled.eval_and_jacobian(scratch, problem.x, &phi)?;
            nfev += 1;
            njev += 1;
            let vals = &scratch.reg_vals[..m];
            let jac = &scratch.reg_jacs[..m * p];
            compiled
                .mapping()
                .latent_jacobian_diag(&phi, &mut dtheta_dphi);

            let cost = if quad_priors {
                let c = assemble_problem_weighted_system(
                    vals,
                    jac,
                    problem,
                    compiled,
                    scratch,
                    &mut jw_mat,
                    &mut rw_vec,
                )?;
                h_mat.gemm_tr(1.0, &jw_mat, &jw_mat, 0.0);
                grad.gemv_tr(1.0, &jw_mat, &rw_vec, 0.0);
                if self.large_residual {
                    for j in 0..p {
                        let mut acc = 0.0;
                        for i in 0..m {
                            acc += jw_mat[(i, j)] * rw_vec[i];
                        }
                        data_grad_buf[j] = acc;
                    }
                }
                c
            } else {
                let mut c = if problem.cov_cholesky.is_some()
                    || !matches!(problem.objective, Objective::LeastSquares)
                {
                    let no_prior_problem = FitProblem {
                        priors: &[],
                        ..problem.clone()
                    };
                    let cd = assemble_problem_weighted_system(
                        vals,
                        jac,
                        &no_prior_problem,
                        compiled,
                        scratch,
                        &mut jw_mat,
                        &mut rw_vec,
                    )?;
                    h_mat.gemm_tr(1.0, &jw_mat, &jw_mat, 0.0);
                    grad.gemv_tr(1.0, &jw_mat, &rw_vec, 0.0);
                    cd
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
                if self.large_residual {
                    data_grad_buf.copy_from(&grad);
                }
                if !problem.priors.is_empty() {
                    c += add_priors_to_normal_eqs(
                        problem.priors,
                        compiled,
                        scratch,
                        &mut h_mat,
                        &mut grad,
                    )?;
                }
                c
            };

            if !cost.is_finite() || !grad.iter().all(|v| v.is_finite()) {
                return Err(FitError::NonFiniteEvaluation);
            }

            if self.large_residual {
                if has_prev_dgw {
                    for j in 0..p {
                        s_vec[j] = phi[j] - prev_phi[j];
                    }
                    j_prev_tr.fill(0.0);
                    for i in 0..m {
                        let swi = problem.sqrt_weights.map_or(1.0, |sw| sw[i]);
                        let r = swi * (problem.y[i] - vals[i]);
                        let (_, rho_p) = problem.loss.eval_rho_and_deriv(r * r);
                        let wr = swi * swi * rho_p * (problem.y[i] - vals[i]);
                        for c_idx in 0..p {
                            j_prev_tr[c_idx] += prev_jac[c_idx * m + i] * wr;
                        }
                    }
                    for j in 0..p {
                        y_sharp[j] = j_prev_tr[j] - data_grad_buf[j];
                        y_full[j] = prev_grad[j] - grad[j];
                    }
                    let s_dot_y_sharp = s_vec.dot(&y_sharp);
                    s_curv.mul_to(&s_vec, &mut s_curv_s);
                    let s_dot_s_s = s_vec.dot(&s_curv_s);
                    if s_dot_s_s.abs() > 1e-30 && s_dot_y_sharp.is_finite() {
                        let tau = (s_dot_y_sharp / s_dot_s_s).clamp(0.0, 1.0);
                        s_curv *= tau;
                        s_curv_s *= tau;
                    }
                    let denom = s_vec.dot(&y_full);
                    if denom > 1e-14 * s_vec.norm() * y_full.norm() {
                        for j in 0..p {
                            v_buf[j] = y_sharp[j] - s_curv_s[j];
                        }
                        let inv_denom = 1.0 / denom;
                        let alpha_dgw = v_buf.dot(&s_vec) * inv_denom * inv_denom;
                        for r in 0..p {
                            for c_idx in 0..p {
                                let num = y_full[r] * v_buf[c_idx] + v_buf[r] * y_full[c_idx];
                                s_curv[(r, c_idx)] +=
                                    (alpha_dgw * y_full[r]) * -y_full[c_idx] + num * inv_denom;
                            }
                        }
                    }
                }
                has_prev_dgw = true;
                prev_phi.copy_from_slice(&phi);
                prev_jac.clear();
                prev_jac.extend_from_slice(jac);
                prev_grad.copy_from(&grad);
            }

            let r_norm = if cost > 1e-300 {
                (2.0 * cost).sqrt()
            } else {
                0.0
            };
            let mut g_cos = 0.0_f64;
            let mut max_kkt_grad = 0.0_f64;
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
                if !compiled
                    .mapping()
                    .is_free_active_bound_kkt(j, phi[j], grad[j])
                {
                    max_kkt_grad = max_kkt_grad.max(grad[j].abs());
                    if cost > 1e-300 && col_norm > 1e-300 {
                        g_cos = g_cos.max(grad[j].abs() / (col_norm * r_norm));
                    }
                }
            }
            let g0_scale = *init_grad_norm.get_or_insert(max_kkt_grad);

            if problem.record_history {
                cost_history.push(cost);
            }
            if let Some(cb) = &problem.callback {
                let info = IterationInfo {
                    iter: niter,
                    cost,
                    grad_norm: g_cos,
                    lambda: sigma,
                    nfev,
                };
                if cb(&info) == CallbackAction::Stop {
                    termination = TerminationReason::UserStopped;
                    break;
                }
            }
            if g_cos <= self.gtol || (iter > 0 && max_kkt_grad <= self.gtol * g0_scale.min(1.0)) {
                termination = TerminationReason::GradientTolerance;
                break;
            }

            for r in 0..p {
                let inv_dr = 1.0 / diag_scale[r];
                scaled_grad[r] = grad[r] * inv_dr;
                for c in 0..p {
                    let h_rc = if self.large_residual {
                        h_mat[(r, c)] + s_curv[(r, c)]
                    } else {
                        h_mat[(r, c)]
                    };
                    h_scaled[(r, c)] = h_rc * inv_dr / diag_scale[c];
                }
                let cur_ratio = compiled.mapping().free_bound_curvature_ratio(r, phi[r]);
                let bound_curv =
                    (-grad[r] * cur_ratio).max(0.0) / (diag_scale[r] * diag_scale[r]).max(1e-60);
                h_scaled[(r, r)] += bound_curv;
            }

            let factor = MoreSorensenFactor::from_indefinite_symmetric(&h_scaled, &scaled_grad)
                .ok_or(FitError::NonFiniteEvaluation)?;

            let mut accepted = false;
            for _inner in 0..64 {
                if sigma > max_sigma {
                    break;
                }
                let ms = factor.solve_cubic(sigma);
                for j in 0..p {
                    dphi[j] = ms.step[j] / diag_scale[j];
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

                let Ok(_) = compiled.eval(scratch, problem.x, &phi_try) else {
                    sigma *= 2.0;
                    continue;
                };
                nfev += 1;

                let Ok(cost_try) =
                    eval_problem_cost(&scratch.reg_vals[..m], problem, compiled, scratch)
                else {
                    sigma *= 2.0;
                    continue;
                };

                let actual_red = cost - cost_try;
                let pred_red = if truncated {
                    let g_dot_d: f64 = (0..p).map(|j| grad[j] * dphi[j]).sum();
                    h_mat.mul_to(&dphi, &mut hd_buf);
                    let q_red = g_dot_d - 0.5 * dphi.dot(&hd_buf);
                    if q_red > 0.0 {
                        q_red
                    } else if g_dot_d > 0.0 {
                        0.5 * g_dot_d
                    } else {
                        0.0
                    }
                } else {
                    ms.pred_red
                };

                if actual_red > 0.0 && pred_red > 0.0 {
                    let rho = actual_red / pred_red;
                    phi.copy_from_slice(&phi_try);
                    if rho >= 0.75 {
                        sigma = (0.5 * sigma).max(min_sigma);
                    } else if rho < 0.25 {
                        sigma = (2.0 * sigma).min(max_sigma);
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

                sigma *= 2.0;
            }

            if !accepted {
                termination = TerminationReason::Stagnated;
                break;
            }
            if !matches!(termination, TerminationReason::MaxIterations) {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::Gaussian;
    use crate::{Model, ParamLinearity, ParamSpec, Weights, dual_component};

    #[test]
    fn cubic_secular_escapes_exact_saddle_point_hard_case() {
        // Exact saddle point: H = diag(-4.0, 2.0), g = [0.0, 0.0] (strictly zero gradient!)
        let h = DMatrix::from_diagonal(&DVector::from_vec(vec![-4.0, 2.0]));
        let g = DVector::from_vec(vec![0.0, 0.0]);
        let factor = MoreSorensenFactor::from_indefinite_symmetric(&h, &g).unwrap();
        let step = factor.solve_cubic(2.0);
        // Global minimizer of -2 p0^2 + p1^2 + (2/3) ||p||^3 is |p0| = 4 / 2 = 2.0, p1 = 0.0
        assert!((step.step[0].abs() - 2.0).abs() < 1e-6, "step={:?}", step.step);
        assert!(step.step[1].abs() < 1e-12);
        assert!(step.pred_red > 2.5, "pred_red={}", step.pred_red);
    }

    #[test]
    fn arc_converges_on_gaussian_rosenbrock_and_large_residual_brown_dennis() {
        let g = Gaussian::new("g_");
        let model = Model::leaf(g.clone());
        let x: Vec<f64> = (0..40).map(|i| -4.0 + 0.2 * (i as f64)).collect();
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| 5.0 * (-0.5 * ((xi - 0.5) / 1.2).powi(2)).exp())
            .collect();
        let mut params = model.make_params().unwrap();
        params.set(g.amplitude(), 2.5).unwrap().bounds(0.0, 20.0).unwrap();
        params.set(g.center(), -0.5).unwrap();
        params.set(g.sigma(), 2.0).unwrap().min(0.2).unwrap();

        let rep = model
            .fit(&params, &x, &y)
            .weights(Weights::Unweighted)
            .solver(CubicRegularization::default())
            .run()
            .unwrap();
        assert!(rep.converged(), "arc gaussian failed: {:?}", rep.termination);
        assert!((rep.value(g.amplitude()).unwrap() - 5.0).abs() < 1e-6);
        assert!((rep.value(g.center()).unwrap() - 0.5).abs() < 1e-6);

        // Large-residual Brown-Dennis with ARC + NL2SOL curvature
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
        let bd_mod = Model::leaf(bd);
        let bd_params = bd_mod.make_params().unwrap();
        let bx: Vec<f64> = (0..20).map(|i| i as f64).collect();
        let by = vec![0.0; 20];
        let brep = bd_mod
            .fit(&bd_params, &bx, &by)
            .weights(Weights::Unweighted)
            .solver(CubicRegularization::default().with_large_residual(true).with_max_iter(300))
            .run()
            .unwrap();
        assert!(brep.converged(), "arc BrownDennis failed: {:?}", brep.termination);
        assert!(
            (brep.rss - 85_822.201_626_356_28).abs() < 1.0,
            "arc BrownDennis rss={:e}",
            brep.rss
        );
    }
}
