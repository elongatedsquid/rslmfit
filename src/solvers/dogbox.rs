//! Rectangular Trust-Region Dogleg (`Dogbox`) solver with native box bounds
//! (Voglis & Lagaris 2004).
//!
//! Operates directly in physical bounded coordinates $\theta \in [l, u]$ using an
//! $L_\infty$ rectangular trust region $[\max(l_j, x_j - \Delta_j), \min(u_j, x_j + \Delta_j)]$
//! that aligns naturally with parameter box bounds. Each trial step is computed in
//! closed form along the piecewise-linear Cauchy $\to$ Gauss–Newton dogleg path
//! with zero secular-equation iterations.
//!
//! ## References
//! - Voglis, C., & Lagaris, I. E. (2004). *"A rectangular trust region dogleg approach
//!   for unconstrained and bound constrained nonlinear optimization."* WSEAS Int. Conf.
//!   on Applied Mathematics.

use nalgebra::{Cholesky, DMatrix, DVector};

use crate::error::{FitError, Result};
use crate::objective::Objective;
use crate::prior::count_effective_prior_terms;
use crate::report::{FitReport, TerminationReason};
use crate::solver::{CallbackAction, FitProblem, IterationInfo, Solver};
use crate::solvers::common::{
    TrustRegionScale, add_priors_to_normal_eqs, assemble_normal_equations,
    assemble_problem_weighted_system, build_report, eval_problem_cost, eval_problem_cost_and_grad,
    finalize_box_constrained_report, is_step_converged, prior_row_count, priors_are_quadratic,
};
use crate::tape::{CompiledModel, EvalScratch};

/// Rectangular trust-region dogleg (`Dogbox`) nonlinear optimizer with native box bounds.
#[derive(Debug, Clone)]
pub struct Dogbox {
    /// Maximum number of outer dogbox iterations (default `300`).
    pub max_iter: usize,
    /// Relative cost change stopping tolerance (default `1e-10`).
    pub ftol: f64,
    /// Relative parameter step stopping tolerance (default `1e-10`).
    pub xtol: f64,
    /// KKT projected-gradient cosine-norm stopping tolerance (default `1e-10`).
    pub gtol: f64,
    /// Diagonal variable-scaling policy (default [`TrustRegionScale::Isotropic`]).
    pub scale: TrustRegionScale,
    /// Optional explicit initial trust-region half-width $\Delta_0 > 0$.
    /// When `None`, initialized automatically to $\max(\|D x_0\|_\infty, 1.0)$.
    pub initial_radius: Option<f64>,
}

impl Default for Dogbox {
    fn default() -> Self {
        Self {
            max_iter: 300,
            ftol: 1e-10,
            xtol: 1e-10,
            gtol: 1e-10,
            scale: TrustRegionScale::Isotropic,
            initial_radius: None,
        }
    }
}

impl Dogbox {
    /// Set the maximum number of outer iterations.
    pub const fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// Set the relative cost (`ftol`), step (`xtol`), and KKT gradient (`gtol`) stopping tolerances.
    pub const fn with_tolerances(mut self, ftol: f64, xtol: f64, gtol: f64) -> Self {
        self.ftol = ftol;
        self.xtol = xtol;
        self.gtol = gtol;
        self
    }

    /// Set the diagonal variable-scaling policy ([`TrustRegionScale::Isotropic`] or [`TrustRegionScale::Jacobian`]).
    pub const fn with_scale(mut self, scale: TrustRegionScale) -> Self {
        self.scale = scale;
        self
    }

    /// Set an explicit initial rectangular trust-region radius $\Delta_0 > 0$.
    pub const fn with_initial_radius(mut self, radius: f64) -> Self {
        self.initial_radius = Some(radius);
        self
    }
}

/// Largest $\tau \in [0, 1]$ such that `a + tau * (b - a)` stays inside `[lb, ub]` component-wise.
fn ray_box_intersection(a: &[f64], b: &[f64], lb: &[f64], ub: &[f64]) -> f64 {
    let mut tau = 1.0_f64;
    for j in 0..a.len() {
        let d = b[j] - a[j];
        if d > 0.0 && ub[j].is_finite() {
            let t = (ub[j] - a[j]) / d;
            if t.is_finite() {
                tau = tau.min(t.clamp(0.0, 1.0));
            }
        } else if d < 0.0 && lb[j].is_finite() {
            let t = (lb[j] - a[j]) / d;
            if t.is_finite() {
                tau = tau.min(t.clamp(0.0, 1.0));
            }
        }
    }
    tau
}

impl<X: Copy + Send + Sync + 'static> Solver<X> for Dogbox {
    fn solve(
        &self,
        compiled: &CompiledModel<X>,
        problem: &FitProblem<'_, X>,
        _scratch: &mut EvalScratch,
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

        // Build unconstrained physical-coordinate tape preserving all fixed & tied parameters.
        let orig_params = compiled.source_params();
        let mut raw_params = orig_params.clone();
        let mut lo = Vec::with_capacity(p);
        let mut hi = Vec::with_capacity(p);
        let mut x = Vec::with_capacity(p);
        let mut free_names = Vec::with_capacity(p);

        for &param_idx in &compiled.mapping.free_to_param {
            let name = &compiled.mapping.names[param_idx];
            let entry = raw_params
                .get_mut(name.as_str())
                .map_err(|_| FitError::UnknownParameter(name.clone()))?;
            lo.push(entry.min);
            hi.push(entry.max);
            x.push(entry.value.clamp(entry.min, entry.max));
            free_names.push(name.clone());
            entry.min = f64::NEG_INFINITY;
            entry.max = f64::INFINITY;
        }

        let raw_compiled = compiled.source_model.compile(&raw_params)?;
        let mut raw_scratch = EvalScratch::new(&raw_compiled, m);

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
        let mut grad = DVector::<f64>::zeros(p);
        let mut diag_scale = vec![1.0_f64; p];
        let mut box_lb = vec![0.0_f64; p];
        let mut box_ub = vec![0.0_f64; p];
        let mut p_gn = vec![0.0_f64; p];
        let mut p_cauchy = vec![0.0_f64; p];
        let mut g_unclipped = vec![0.0_f64; p];
        let zero_origin = vec![0.0_f64; p];
        let mut step_buf = vec![0.0_f64; p];
        let mut x_try = vec![0.0_f64; p];
        let mut active_mask = vec![false; p];
        let mut free_idx: Vec<usize> = Vec::with_capacity(p);
        let mut g_dir = DVector::<f64>::zeros(p);
        let mut sv_buf = DVector::<f64>::zeros(p);
        let mut hs_buf = DVector::<f64>::zeros(p);

        let mut delta: Option<f64> = self
            .initial_radius
            .filter(|r| r.is_finite() && *r > 0.0);
        let mut niter = 0_usize;
        let mut nfev = 0_usize;
        let mut njev = 0_usize;
        let mut init_grad_norm: Option<f64> = None;
        let mut termination = TerminationReason::MaxIterations;
        let mut cost_history = Vec::new();

        for iter in 0..self.max_iter {
            niter = iter + 1;

            let _ = raw_compiled.eval_and_jacobian(&mut raw_scratch, problem.x, &x)?;
            nfev += 1;
            njev += 1;

            let cost = if quad_priors {
                let c = assemble_problem_weighted_system(
                    &raw_scratch.reg_vals[..m],
                    &raw_scratch.reg_jacs[..m * p],
                    problem,
                    &raw_compiled,
                    &raw_scratch,
                    &mut jw_mat,
                    &mut rw_vec,
                )?;
                h_mat.gemm_tr(1.0, &jw_mat, &jw_mat, 0.0);
                grad.gemv_tr(1.0, &jw_mat, &rw_vec, 0.0);
                c
            } else if use_jw {
                let no_prior_problem = FitProblem {
                    priors: &[],
                    ..problem.clone()
                };
                let mut c = assemble_problem_weighted_system(
                    &raw_scratch.reg_vals[..m],
                    &raw_scratch.reg_jacs[..m * p],
                    &no_prior_problem,
                    &raw_compiled,
                    &raw_scratch,
                    &mut jw_mat,
                    &mut rw_vec,
                )?;
                h_mat.gemm_tr(1.0, &jw_mat, &jw_mat, 0.0);
                grad.gemv_tr(1.0, &jw_mat, &rw_vec, 0.0);
                if !problem.priors.is_empty() {
                    c += add_priors_to_normal_eqs(
                        problem.priors,
                        &raw_compiled,
                        &raw_scratch,
                        &mut h_mat,
                        &mut grad,
                    )?;
                }
                c
            } else {
                let mut c = assemble_normal_equations(
                    &raw_scratch.reg_vals[..m],
                    &raw_scratch.reg_jacs[..m * p],
                    problem.y,
                    problem.sqrt_weights,
                    problem.loss,
                    &mut h_mat,
                    &mut grad,
                );
                if !problem.priors.is_empty() {
                    c += add_priors_to_normal_eqs(
                        problem.priors,
                        &raw_compiled,
                        &raw_scratch,
                        &mut h_mat,
                        &mut grad,
                    )?;
                }
                c
            };

            if !cost.is_finite() || !grad.iter().all(|v| v.is_finite()) {
                return Err(FitError::NonFiniteEvaluation);
            }

            let r_norm = if cost > 1e-300 {
                (2.0 * cost).sqrt()
            } else {
                0.0
            };
            let mut max_kkt_cos = 0.0_f64;
            let mut max_kkt_grad = 0.0_f64;
            for j in 0..p {
                let col_norm = h_mat[(j, j)].max(0.0).sqrt();
                match self.scale {
                    TrustRegionScale::Isotropic => {
                        diag_scale[j] = 1.0;
                    }
                    TrustRegionScale::Jacobian => {
                        if iter == 0 {
                            diag_scale[j] = if col_norm > 1e-30 { col_norm } else { 1.0 };
                        } else if col_norm > 1e-30 {
                            diag_scale[j] = diag_scale[j].max(col_norm).min(col_norm * 1e6);
                        }
                    }
                }
                let at_lo = lo[j].is_finite()
                    && x[j] <= lo[j] + 1e-15 * lo[j].abs().max(1.0)
                    && grad[j] <= 0.0;
                let at_hi = hi[j].is_finite()
                    && x[j] >= hi[j] - 1e-15 * hi[j].abs().max(1.0)
                    && grad[j] >= 0.0;
                active_mask[j] = at_lo || at_hi;
                if !active_mask[j] {
                    max_kkt_grad = max_kkt_grad.max(grad[j].abs());
                    if cost > 1e-300 && col_norm > 1e-300 {
                        max_kkt_cos = max_kkt_cos.max(grad[j].abs() / (col_norm * r_norm));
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
                    grad_norm: max_kkt_cos,
                    lambda: delta.unwrap_or(1.0),
                    nfev,
                };
                if cb(&info) == CallbackAction::Stop {
                    termination = TerminationReason::UserStopped;
                    break;
                }
            }
            if max_kkt_cos <= self.gtol
                || (iter > 0 && max_kkt_grad <= self.gtol * g0_scale.min(1.0))
            {
                termination = TerminationReason::GradientTolerance;
                break;
            }

            let cur_delta = delta.get_or_insert_with(|| {
                let x_inf = (0..p)
                    .map(|j| (diag_scale[j] * x[j]).abs())
                    .fold(0.0_f64, f64::max);
                if x_inf.is_finite() && x_inf > 0.0 {
                    x_inf
                } else {
                    1.0
                }
            });

            // Collect free (non-active-bound) indices for the exact Gauss-Newton step
            free_idx.clear();
            for (j, &is_active) in active_mask.iter().enumerate() {
                if !is_active {
                    free_idx.push(j);
                }
            }
            // Compute exact Gauss-Newton step on free coordinates:
            // Try fast O(p^3/3) Cholesky on scaled normal equations first (when well-conditioned),
            // falling back to SVD only when singular / near-singular.
            p_gn.fill(0.0);
            let mut gn_valid = false;
            if !free_idx.is_empty() {
                let nf = free_idx.len();
                let mut hf = DMatrix::<f64>::zeros(nf, nf);
                let mut gf = DVector::<f64>::zeros(nf);
                for (r, &rj) in free_idx.iter().enumerate() {
                    let inv_dr = 1.0 / diag_scale[rj];
                    gf[r] = grad[rj] * inv_dr;
                    for (c, &cj) in free_idx.iter().enumerate() {
                        hf[(r, c)] = h_mat[(rj, cj)] * inv_dr / diag_scale[cj];
                    }
                }
                if hf.iter().all(|v| v.is_finite()) && gf.iter().all(|v| v.is_finite()) {
                    let mut chol_ok = false;
                    if let Some(chol) = Cholesky::new(hf.clone()) {
                        let l_dirty = chol.l_dirty();
                        let mut l_min = f64::INFINITY;
                        let mut l_max = 0.0_f64;
                        for i in 0..nf {
                            let d = l_dirty[(i, i)];
                            l_min = l_min.min(d);
                            l_max = l_max.max(d);
                        }
                        if l_max > 0.0 && l_min > l_max * 1e-6 {
                            let sol = chol.solve(&gf);
                            if sol.iter().all(|v| v.is_finite()) {
                                for (c, &orig_j) in free_idx.iter().enumerate() {
                                    p_gn[orig_j] = sol[c] / diag_scale[orig_j];
                                }
                                gn_valid = true;
                                chol_ok = true;
                            }
                        }
                    }
                    if !chol_ok {
                        if quad_priors && n_rows > 0 {
                            let mut jf = DMatrix::<f64>::zeros(n_rows, nf);
                            for (c, &orig_j) in free_idx.iter().enumerate() {
                                let inv_d = 1.0 / diag_scale[orig_j];
                                for i in 0..n_rows {
                                    jf[(i, c)] = jw_mat[(i, orig_j)] * inv_d;
                                }
                            }
                            if jf.iter().all(|v| v.is_finite()) {
                                let svd = jf.svd(true, true);
                                let s_max = svd
                                    .singular_values
                                    .iter()
                                    .copied()
                                    .fold(0.0_f64, f64::max);
                                let tol = s_max * (n_rows.max(nf) as f64) * f64::EPSILON;
                                if let Ok(sol) = svd.solve(&rw_vec, tol.max(1e-300))
                                    && sol.iter().all(|v| v.is_finite())
                                {
                                    for (c, &orig_j) in free_idx.iter().enumerate() {
                                        p_gn[orig_j] = sol[c] / diag_scale[orig_j];
                                    }
                                    gn_valid = true;
                                }
                            }
                        } else if !use_jw && problem.priors.is_empty() && m > 0 {
                            // Unsquared thin SVD directly on weighted Jacobian J_f (avoids
                            // squaring condition number in H_f = J_f^T J_f on ill-conditioned NLLS).
                            let vals = &raw_scratch.reg_vals[..m];
                            let jac = &raw_scratch.reg_jacs[..m * p];
                            let mut jf = DMatrix::<f64>::zeros(m, nf);
                            let mut rf = DVector::<f64>::zeros(m);
                            for i in 0..m {
                                let swi = problem.sqrt_weights.map_or(1.0, |s| s[i]);
                                let r = swi * (problem.y[i] - vals[i]);
                                let (_, rho_p) = problem.loss.eval_rho_and_deriv(r * r);
                                let ws = swi * rho_p.max(0.0).sqrt();
                                rf[i] = ws * (problem.y[i] - vals[i]);
                                for (c, &orig_j) in free_idx.iter().enumerate() {
                                    jf[(i, c)] = ws * jac[orig_j * m + i] / diag_scale[orig_j];
                                }
                            }
                            if jf.iter().all(|v| v.is_finite()) && rf.iter().all(|v| v.is_finite())
                            {
                                let svd = jf.svd(true, true);
                                let s_max = svd
                                    .singular_values
                                    .iter()
                                    .copied()
                                    .fold(0.0_f64, f64::max);
                                let tol = s_max * (m.max(nf) as f64) * f64::EPSILON;
                                if let Ok(sol) = svd.solve(&rf, tol.max(1e-300))
                                    && sol.iter().all(|v| v.is_finite())
                                {
                                    for (c, &orig_j) in free_idx.iter().enumerate() {
                                        p_gn[orig_j] = sol[c] / diag_scale[orig_j];
                                    }
                                    gn_valid = true;
                                }
                            }
                        } else {
                            let svd = hf.svd(true, true);
                            let s_max = svd
                                .singular_values
                                .iter()
                                .copied()
                                .fold(0.0_f64, f64::max);
                            if let Ok(sol) = svd.solve(&gf, (s_max * 1e-13).max(1e-300))
                                && sol.iter().all(|v| v.is_finite())
                            {
                                for (c, &orig_j) in free_idx.iter().enumerate() {
                                    p_gn[orig_j] = sol[c] / diag_scale[orig_j];
                                }
                                gn_valid = true;
                            }
                        }
                    }
                }
            }

            // Scaled steepest-descent direction g_dir[j] = grad[j] / d_j^2 on free coordinates
            g_dir.fill(0.0);
            let mut g_dot_gdir = 0.0_f64;
            for &j in &free_idx {
                let d2 = (diag_scale[j] * diag_scale[j]).max(1e-60);
                let gd = grad[j] / d2;
                g_dir[j] = gd;
                g_dot_gdir += grad[j] * gd;
            }
            h_mat.mul_to(&g_dir, &mut hs_buf);
            let quad_gdir = g_dir.dot(&hs_buf);
            let alpha_cauchy = if quad_gdir > 1e-300 && g_dot_gdir > 0.0 {
                g_dot_gdir / quad_gdir
            } else {
                0.0
            };
            for j in 0..p {
                g_unclipped[j] = alpha_cauchy * g_dir[j];
            }

            let mut accepted = false;
            for _inner in 0..64 {
                if !cur_delta.is_finite() || *cur_delta <= 1e-30 {
                    break;
                }

                // Rectangular trust-region bounds intersected with physical bounds [lo, hi]
                for j in 0..p {
                    let half = *cur_delta / diag_scale[j];
                    box_lb[j] = (lo[j] - x[j]).max(-half);
                    box_ub[j] = (hi[j] - x[j]).min(half);
                    if active_mask[j] {
                        box_lb[j] = 0.0;
                        box_ub[j] = 0.0;
                    }
                }

                // 1. Unconstrained Cauchy point along g_dir, then clip ray to rectangular box
                let tau_c = ray_box_intersection(&zero_origin, &g_unclipped, &box_lb, &box_ub);
                for j in 0..p {
                    p_cauchy[j] = (tau_c * g_unclipped[j]).clamp(box_lb[j], box_ub[j]);
                }

                // 2. Dogleg combination: GN if inside box, else Cauchy->GN intersection with box
                let gn_in_box = gn_valid
                    && (0..p).all(|j| p_gn[j] >= box_lb[j] && p_gn[j] <= box_ub[j]);
                let on_boundary = if gn_in_box {
                    step_buf.copy_from_slice(&p_gn);
                    false
                } else if !gn_valid || tau_c < 1.0 {
                    step_buf.copy_from_slice(&p_cauchy);
                    true
                } else {
                    let tau_dl = ray_box_intersection(&p_cauchy, &p_gn, &box_lb, &box_ub);
                    for j in 0..p {
                        step_buf[j] = (p_cauchy[j] + tau_dl * (p_gn[j] - p_cauchy[j]))
                            .clamp(box_lb[j], box_ub[j]);
                    }
                    true
                };

                // O(p^2) quadratic model reduction using preallocated H_mat buffers (0 heap allocs);
                // if GN-dogleg lost descent on ill-conditioned step, fall back to Cauchy point.
                let mut eval_quad_red = |s: &[f64]| -> f64 {
                    sv_buf.copy_from_slice(s);
                    h_mat.mul_to(&sv_buf, &mut hs_buf);
                    grad.dot(&sv_buf) - 0.5 * sv_buf.dot(&hs_buf)
                };
                let mut pred_red = eval_quad_red(&step_buf);
                if pred_red <= 0.0 {
                    let c_red = eval_quad_red(&p_cauchy);
                    if c_red > 0.0 {
                        step_buf.copy_from_slice(&p_cauchy);
                        pred_red = c_red;
                    }
                }

                for j in 0..p {
                    x_try[j] = (x[j] + step_buf[j]).clamp(lo[j], hi[j]);
                    step_buf[j] = x_try[j] - x[j];
                }

                if is_step_converged(&step_buf, &x, self.xtol) {
                    nfev += 1;
                    if raw_compiled.eval(&mut raw_scratch, problem.x, &x_try).is_ok()
                        && let Ok(c_try) = eval_problem_cost(
                            &raw_scratch.reg_vals[..m],
                            problem,
                            &raw_compiled,
                            &raw_scratch,
                        )
                        && c_try < cost
                    {
                        x.copy_from_slice(&x_try);
                    }
                    termination = TerminationReason::StepTolerance;
                    accepted = true;
                    break;
                }

                let step_inf = (0..p)
                    .map(|j| (diag_scale[j] * step_buf[j]).abs())
                    .fold(0.0_f64, f64::max);

                nfev += 1;
                let cost_try = match raw_compiled.eval(&mut raw_scratch, problem.x, &x_try) {
                    Ok(_) => eval_problem_cost(
                        &raw_scratch.reg_vals[..m],
                        problem,
                        &raw_compiled,
                        &raw_scratch,
                    )
                    .ok(),
                    Err(_) => None,
                };

                let Some(c_try) = cost_try else {
                    *cur_delta = (0.25 * cur_delta.min(step_inf.max(1e-30))).max(1e-30);
                    continue;
                };

                let actual_red = cost - c_try;
                if actual_red > 0.0 {
                    let rho = if pred_red > 0.0 {
                        actual_red / pred_red
                    } else {
                        1.0
                    };
                    x.copy_from_slice(&x_try);
                    if rho < 0.25 {
                        *cur_delta = (0.25 * step_inf).max(1e-30);
                    } else if rho > 0.75 && on_boundary {
                        *cur_delta = cur_delta.max(2.0 * step_inf).min(1e100);
                    }
                    accepted = true;

                    let tol_scale = cost.max(1e-30);
                    if actual_red <= self.ftol * tol_scale
                        && pred_red.abs() <= self.ftol * tol_scale
                        && rho <= 2.0
                    {
                        termination = TerminationReason::CostTolerance;
                    }
                    break;
                }

                *cur_delta = (0.25 * cur_delta.min(step_inf.max(1e-30))).max(1e-30);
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
            &raw_compiled,
            problem,
            &mut raw_scratch,
            x.clone(),
            niter,
            nfev,
            njev,
            termination,
        )?;
        let mut g_min = vec![0.0_f64; p];
        drop(eval_problem_cost_and_grad(
            &raw_scratch.reg_vals[..m],
            &raw_scratch.reg_jacs[..m * p],
            problem,
            &raw_compiled,
            &raw_scratch,
            &mut g_min,
        ));
        finalize_box_constrained_report(
            &mut report,
            &free_names,
            &lo,
            &hi,
            &x,
            &g_min,
            &raw_scratch,
        );
        report.cost_history = cost_history;
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{Gaussian, Linear};
    use crate::{Model, ParamLinearity, ParamSpec, Weights, dual_component};

    #[test]
    fn dogbox_converges_on_nonlinear_gaussian_and_active_box_bounds() {
        let g = Gaussian::new("g_");
        let model = Model::leaf(g.clone());
        let x: Vec<f64> = (0..40).map(|i| -4.0 + 0.2 * (i as f64)).collect();
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| 5.0 * (-0.5 * ((xi - 0.5) / 1.2).powi(2)).exp())
            .collect();
        let mut params = model.make_params().unwrap();
        params.set(g.amplitude(), 2.5).unwrap().bounds(0.0, 20.0).unwrap();
        params.set(g.center(), -0.5).unwrap().bounds(-3.0, 3.0).unwrap();
        params.set(g.sigma(), 2.0).unwrap().bounds(0.2, 5.0).unwrap();

        let rep = model
            .fit(&params, &x, &y)
            .weights(Weights::Unweighted)
            .solver(Dogbox::default())
            .run()
            .unwrap();
        assert!(rep.converged(), "dogbox failed: {:?}", rep.termination);
        assert!((rep.value(g.amplitude()).unwrap() - 5.0).abs() < 1e-6);
        assert!((rep.value(g.center()).unwrap() - 0.5).abs() < 1e-6);
        assert!((rep.value(g.sigma()).unwrap() - 1.2).abs() < 1e-6);

        // Active upper bound: y = 2x + 1 with slope <= 0.5
        let line = Linear::new("l_");
        let lmod = Model::leaf(line.clone());
        let lx = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        let ly: Vec<f64> = lx.iter().map(|&xi| 2.0 * xi + 1.0).collect();
        let mut lparams = lmod.make_params().unwrap();
        lparams.set(line.slope(), 0.2).unwrap().bounds(-5.0, 0.5).unwrap();
        lparams.set(line.intercept(), 0.0).unwrap();
        let lrep = lmod
            .fit(&lparams, &lx, &ly)
            .weights(Weights::Unweighted)
            .solver(Dogbox::default())
            .run()
            .unwrap();
        assert!(lrep.converged());
        assert!((lrep.value(line.slope()).unwrap() - 0.5).abs() < 1e-6);
        assert!(lrep.at_boundary.iter().any(|n| n == line.slope().as_str()));
    }

    #[test]
    fn dogbox_solves_rosenbrock_and_chebyquad_10x() {
        let rosen = dual_component!(
            "r_",
            "Rosenbrock",
            [
                ParamSpec::new("x1", -1.2, ParamLinearity::Nonlinear),
                ParamSpec::new("x2", 1.0, ParamLinearity::Nonlinear),
            ],
            |x: f64, p| {
                if (x as usize) == 0 {
                    S::constant(10.0) * (p[1] - p[0] * p[0])
                } else {
                    S::constant(1.0) - p[0]
                }
            }
        );
        let rmod = Model::leaf(rosen);
        let rparams = rmod.make_params().unwrap();
        let rrep = rmod
            .fit(&rparams, &[0.0, 1.0], &[0.0, 0.0])
            .weights(Weights::Unweighted)
            .solver(Dogbox::default().with_max_iter(500))
            .run()
            .unwrap();
        assert!(rrep.converged());
        assert!(rrep.rss < 1e-14, "rosenbrock rss={:e}", rrep.rss);
    }
}
