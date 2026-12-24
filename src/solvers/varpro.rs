//! Separable Nonlinear Least-Squares Variable Projection solver (`VarPro`).
//!
//! Uses Golub–Pereyra / Kaufman projection to eliminate all jointly-linear
//! parameters (tagged [`ParamLinearity::Linear`](crate::component::ParamLinearity::Linear),
//! e.g., peak amplitudes, step heights, and polynomial/spline coefficients, including
//! inside multiplicative/divisive subtrees such as `(env * peak) + bkg`) analytically
//! at every step via active-set thin SVD, optimizing only the reduced nonlinear subspace
//! with column-equilibrated Nielsen-damped LM.
//!
//! Natively supports unweighted OLS, WLS, correlated GLS (`Weights::Covariance`),
//! box-bounded linear parameters (via Lawson–Hanson active-set BVLS with O'Leary & Rust
//! 2013 active-bound covariance projection), and quadratic priors
//! ([`Prior::Gaussian`](crate::prior::Prior::Gaussian) and
//! [`Prior::SmoothnessL2`](crate::prior::Prior::SmoothnessL2)).
//! Automatically falls back to [`TrustRegionLm`] when the problem has no linear/nonlinear
//! split, uses a non-quadratic robust loss or non-Gaussian objective, or includes
//! [`Prior::Custom`](crate::prior::Prior::Custom).
//!
//! # References
//! - Golub, G. H., & Pereyra, V. (1973), *"The differentiation of pseudo-inverses and
//!   nonlinear least squares problems whose variables separate"*, *SIAM J. Numer. Anal.*
//!   10(2), 413–432 (<https://doi.org/10.1137/0710036>).
//! - Kaufman, L. (1975), *"A variable projection method for solving separable nonlinear
//!   least squares problems"*, *BIT Numer. Math.* 15(1), 49–57
//!   (<https://doi.org/10.1007/BF01932995>).
//! - O'Leary, D. P., & Rust, B. W. (2013), *"Variable projection for nonlinear least
//!   squares problems"*, *Comput. Optim. Appl.* 54(3), 579–593
//!   (<https://doi.org/10.1007/s10589-012-9492-9>).

use nalgebra::{DMatrix, DVector};

use crate::error::{FitError, Result};
use crate::objective::Objective;
use crate::params::{BoundTransform, ParamRole};
use crate::prior::count_effective_prior_terms;
use crate::report::{FitReport, TerminationReason};
use crate::solver::{CallbackAction, FitProblem, IterationInfo, Solver};
use crate::solvers::TrustRegionLm;
use crate::solvers::common::{
    assemble_problem_weighted_system, build_report, eval_problem_cost, prior_row_count,
    priors_are_quadratic, project_active_free_columns_covariance, scaled_gradient_cos_norm,
};
use crate::tape::{CompiledModel, EvalScratch};

/// Golub–Pereyra / Kaufman Variable Projection solver.
#[derive(Debug, Clone)]
pub struct VarPro {
    /// Maximum number of outer reduced-subspace LM iterations (default `250`).
    pub max_iter: usize,
    /// Relative cost change stopping tolerance (default `1e-10`).
    pub ftol: f64,
    /// Relative nonlinear parameter step stopping tolerance (default `1e-10`).
    pub xtol: f64,
    /// Scaled gradient cosine-norm stopping tolerance (default `1e-10`).
    pub gtol: f64,
    /// Initial Levenberg-Marquardt damping factor $\lambda_0$ (default `1e-3`).
    pub initial_lambda: f64,
    /// Maximum allowed damping factor before reporting [`TerminationReason::Stagnated`] (default `1e16`).
    pub max_lambda: f64,
}

impl Default for VarPro {
    fn default() -> Self {
        Self {
            max_iter: 250,
            ftol: 1e-10,
            xtol: 1e-10,
            gtol: 1e-10,
            initial_lambda: 1e-3,
            max_lambda: 1e16,
        }
    }
}

impl VarPro {
    /// Set the maximum number of outer iterations.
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
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ActiveBound {
    Free,
    Lower,
    Upper,
}

struct LinearSlot {
    free_idx: usize,
    param_idx: usize,
    lo: f64,
    hi: f64,
}

impl<X: Copy + Send + Sync + 'static> Solver<X> for VarPro {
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
        let n_prior_rows = if priors_are_quadratic(problem.priors) {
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

        // Greedily partition free parameters into a jointly-linear set vs nonlinear set.
        let mut lin_slots: Vec<LinearSlot> = Vec::new();
        let mut lin_param_indices: Vec<usize> = Vec::new();
        let mut nl_free: Vec<usize> = Vec::new();
        for (free_idx, &param_idx) in compiled.mapping.free_to_param.iter().enumerate() {
            if let ParamRole::Free { transform, .. } = compiled.mapping.roles[param_idx] {
                let mut trial = lin_param_indices.clone();
                trial.push(param_idx);
                if compiled.is_jointly_linear(&trial) {
                    let (lo, hi) = match transform {
                        BoundTransform::Unconstrained => (f64::NEG_INFINITY, f64::INFINITY),
                        BoundTransform::Lower(l) => (l, f64::INFINITY),
                        BoundTransform::Upper(u) => (f64::NEG_INFINITY, u),
                        BoundTransform::Box { min, max } => (min, max),
                    };
                    lin_param_indices.push(param_idx);
                    lin_slots.push(LinearSlot {
                        free_idx,
                        param_idx,
                        lo,
                        hi,
                    });
                    continue;
                }
            }
            nl_free.push(free_idx);
        }

        // Fallback to TrustRegionLm when problem is not separable, uses robust loss,
        // non-Gaussian objective, or non-quadratic Prior::Custom.
        if !problem.loss.is_linear()
            || problem.objective != Objective::LeastSquares
            || !priors_are_quadratic(problem.priors)
            || lin_slots.is_empty()
            || nl_free.is_empty()
        {
            return TrustRegionLm {
                max_iter: self.max_iter,
                ftol: self.ftol,
                xtol: self.xtol,
                gtol: self.gtol,
                initial_lambda: self.initial_lambda,
                max_lambda: self.max_lambda,
                ..TrustRegionLm::default()
            }
            .solve(compiled, problem, scratch);
        }

        // Build an internal tape where linear parameters are unconstrained in physical
        // coordinates (so `jac` columns are the exact physical basis without dividing by
        // `dtheta/dphi`, even at exact bounds), while nonlinear parameters keep their
        // original smooth bound bijections.
        let mut vp_params = compiled.source_params().clone();
        for &param_idx in &lin_param_indices {
            let name = &compiled.mapping.names[param_idx];
            if let Ok(entry) = vp_params.get_mut(name.as_str()) {
                entry.min = f64::NEG_INFINITY;
                entry.max = f64::INFINITY;
            }
        }
        let vp_compiled = compiled.source_model.compile(&vp_params)?;
        let mut vp_scratch = EvalScratch::new(&vp_compiled, m);

        let n_lin = lin_slots.len();
        let n_nl = nl_free.len();
        let n_rows = m + n_prior_rows;

        let mut phi_vp = vp_compiled.initial_phi().to_vec();
        let mut phi_try = phi_vp.clone();
        let mut diag_scale = vec![0.0_f64; n_nl];

        let mut full_jw = DMatrix::<f64>::zeros(n_rows, p);
        let mut full_rw = DVector::<f64>::zeros(n_rows);
        let mut phi_mat = DMatrix::<f64>::zeros(n_rows, n_lin);
        let mut y_target = DVector::<f64>::zeros(n_rows);
        let mut j_nl = DMatrix::<f64>::zeros(n_rows, n_nl);
        let mut a_nl = DMatrix::<f64>::zeros(n_nl, n_nl);
        let mut scaled_grad = DVector::<f64>::zeros(n_nl);

        let mut lambda = self.initial_lambda;
        let mut nu = 2.0_f64;
        let mut niter = 0_usize;
        let mut nfev = 0_usize;
        let mut njev = 0_usize;
        let mut termination = TerminationReason::MaxIterations;
        let mut cost_history = Vec::new();

        // Helper closure: project linear parameters optimally (including GLS & quadratic
        // priors) for the current nonlinear slice of `phi_vec` via Lawson-Hanson BVLS.
        let project_linear = |phi_vec: &mut [f64],
                              vp_sc: &mut EvalScratch,
                              full_jw: &mut DMatrix<f64>,
                              full_rw: &mut DVector<f64>,
                              phi_mat: &mut DMatrix<f64>,
                              y_target: &mut DVector<f64>|
         -> Result<(DMatrix<f64>, f64, Vec<ActiveBound>)> {
            let _ = vp_compiled.eval_and_jacobian(vp_sc, problem.x, phi_vec)?;
            let _ = assemble_problem_weighted_system(
                &vp_sc.reg_vals[..m],
                &vp_sc.reg_jacs[..m * p],
                problem,
                &vp_compiled,
                vp_sc,
                full_jw,
                full_rw,
            )?;

            // Because full_jw * c + offset = model (data) and -full_rw = model - y (data)
            // / e_prior (priors), the exact linear residual at `c` is:
            //   r(c) = full_rw + sum_col full_jw[:, lin_col] * (c_curr[col] - c[col])
            //        = y_target - phi_mat * c
            // where phi_mat[:, col] = full_jw[:, slot.free_idx]
            //   and y_target = full_rw + sum_col phi_mat[:, col] * c_curr[col].
            for (col, slot) in lin_slots.iter().enumerate() {
                phi_mat
                    .column_mut(col)
                    .copy_from(&full_jw.column(slot.free_idx));
            }
            for i in 0..n_rows {
                let mut rhs = full_rw[i];
                for (col, slot) in lin_slots.iter().enumerate() {
                    rhs = phi_mat[(i, col)].mul_add(phi_vec[slot.free_idx], rhs);
                }
                y_target[i] = rhs;
            }

            let mut state = vec![ActiveBound::Free; n_lin];
            let mut c_vals: Vec<f64> = lin_slots
                .iter()
                .map(|slot| phi_vec[slot.free_idx].clamp(slot.lo, slot.hi))
                .collect();
            let mut u_r = DMatrix::<f64>::zeros(n_rows, 0);

            let max_as_iters = (4 * n_lin).max(4) + 1;
            for _as_iter in 0..max_as_iters {
                let free_cols: Vec<usize> = (0..n_lin)
                    .filter(|&c| matches!(state[c], ActiveBound::Free))
                    .collect();

                let (svd_u_opt, svd_s_opt) = if free_cols.is_empty() {
                    (None, None)
                } else {
                    let n_f = free_cols.len();
                    let mut phi_sub = DMatrix::<f64>::zeros(n_rows, n_f);
                    for (sub_c, &orig_c) in free_cols.iter().enumerate() {
                        phi_sub.column_mut(sub_c).copy_from(&phi_mat.column(orig_c));
                    }
                    let mut y_rem = y_target.clone();
                    for (orig_c, &st) in state.iter().enumerate() {
                        if !matches!(st, ActiveBound::Free) {
                            let c_act = c_vals[orig_c];
                            for i in 0..n_rows {
                                y_rem[i] = (-c_act).mul_add(phi_mat[(i, orig_c)], y_rem[i]);
                            }
                        }
                    }

                    if !phi_sub.iter().chain(y_rem.iter()).all(|v| v.is_finite()) {
                        return Err(FitError::NonFiniteEvaluation);
                    }
                    let svd_sub = phi_sub.svd(true, true);
                    let c_sub = svd_sub
                        .solve(&y_rem, 1e-12)
                        .map_err(|_| FitError::SingularCovariance)?;

                    let mut newly_clamped = false;
                    for (sub_c, &orig_c) in free_cols.iter().enumerate() {
                        let c_raw = c_sub[sub_c];
                        let slot = &lin_slots[orig_c];
                        if slot.lo.is_finite() && c_raw <= slot.lo {
                            c_vals[orig_c] = slot.lo;
                            state[orig_c] = ActiveBound::Lower;
                            newly_clamped = true;
                        } else if slot.hi.is_finite() && c_raw >= slot.hi {
                            c_vals[orig_c] = slot.hi;
                            state[orig_c] = ActiveBound::Upper;
                            newly_clamped = true;
                        } else {
                            c_vals[orig_c] = c_raw;
                        }
                    }

                    if newly_clamped {
                        continue;
                    }
                    (svd_sub.u, Some(svd_sub.singular_values))
                };

                // Lawson-Hanson KKT dual check: release an active bound if its gradient
                // points strictly back into the feasible interior.
                let mut res = y_target.clone();
                for orig_c in 0..n_lin {
                    let cc = c_vals[orig_c];
                    for i in 0..n_rows {
                        res[i] = (-cc).mul_add(phi_mat[(i, orig_c)], res[i]);
                    }
                }
                let res_norm = res.norm().max(1e-30);
                let mut best_release: Option<(usize, f64)> = None;
                for (orig_c, &st) in state.iter().enumerate() {
                    let col = phi_mat.column(orig_c);
                    let col_norm = col.norm();
                    if col_norm <= 1e-30 {
                        continue;
                    }
                    let w = col.dot(&res);
                    let score = match st {
                        ActiveBound::Free => 0.0,
                        ActiveBound::Lower if w > 1e-12 * col_norm * res_norm => w / col_norm,
                        ActiveBound::Upper if w < -1e-12 * col_norm * res_norm => -w / col_norm,
                        _ => 0.0,
                    };
                    if score > best_release.map_or(0.0, |(_, s)| s) {
                        best_release = Some((orig_c, score));
                    }
                }
                if let Some((rel_col, _)) = best_release {
                    state[rel_col] = ActiveBound::Free;
                    continue;
                }

                // Converged active set: extract thin U_r (n_rows x r) over interior free columns.
                u_r = if let (Some(u), Some(s)) = (svd_u_opt, svd_s_opt) {
                    let s_max = s.iter().copied().fold(0.0_f64, f64::max);
                    let tol = s_max * 1e-12;
                    let rank = s.iter().filter(|&&sv| sv > tol).count();
                    u.columns(0, rank).into_owned()
                } else {
                    DMatrix::zeros(n_rows, 0)
                };
                break;
            }

            // Write optimal physical linear parameters into `phi_vec`
            for (col, slot) in lin_slots.iter().enumerate() {
                phi_vec[slot.free_idx] = c_vals[col];
            }

            // Re-evaluate total cost (data + GLS + priors) at updated linear parameters
            let _ = vp_compiled.eval(vp_sc, problem.x, phi_vec)?;
            let cost = eval_problem_cost(&vp_sc.reg_vals[..m], problem, &vp_compiled, vp_sc)?;

            Ok((u_r, cost, state))
        };

        // Initial linear projection before outer loop
        let (mut u_r, mut cost, mut lin_state) = project_linear(
            &mut phi_vp,
            &mut vp_scratch,
            &mut full_jw,
            &mut full_rw,
            &mut phi_mat,
            &mut y_target,
        )?;
        nfev += 2;
        njev += 1;

        for iter in 0..self.max_iter {
            niter = iter + 1;

            // 1. Evaluate full weighted system at (alpha, c*(alpha)) and form Kaufman J_vp
            let _ = vp_compiled.eval_and_jacobian(&mut vp_scratch, problem.x, &phi_vp)?;
            nfev += 1;
            njev += 1;

            let _ = assemble_problem_weighted_system(
                &vp_scratch.reg_vals[..m],
                &vp_scratch.reg_jacs[..m * p],
                problem,
                &vp_compiled,
                &vp_scratch,
                &mut full_jw,
                &mut full_rw,
            )?;

            for (c, &f_idx) in nl_free.iter().enumerate() {
                j_nl.column_mut(c).copy_from(&full_jw.column(f_idx));
            }

            // Kaufman projection: J_vp = J_nl - U_r * (U_r^T * J_nl)
            let j_vp = if u_r.ncols() > 0 {
                let proj = u_r.transpose() * &j_nl;
                &j_nl - (&u_r * proj)
            } else {
                j_nl.clone()
            };

            let h_nl = j_vp.transpose() * &j_vp;
            let grad_nl = j_vp.transpose() * &full_rw;

            for j in 0..n_nl {
                let col_norm = h_nl[(j, j)].max(0.0).sqrt();
                if iter == 0 {
                    diag_scale[j] = if col_norm > 1e-30 { col_norm } else { 1.0 };
                } else {
                    diag_scale[j] = diag_scale[j].max(col_norm);
                }
            }

            let g_cos = scaled_gradient_cos_norm(grad_nl.as_slice(), &h_nl, cost);
            if problem.record_history {
                cost_history.push(cost);
            }
            if let Some(cb) = &problem.callback {
                let info = IterationInfo {
                    iter: niter,
                    cost,
                    grad_norm: g_cos,
                    lambda,
                    nfev,
                };
                if cb(&info) == CallbackAction::Stop {
                    termination = TerminationReason::UserStopped;
                    break;
                }
            }
            if g_cos <= self.gtol {
                termination = TerminationReason::GradientTolerance;
                break;
            }

            for j in 0..n_nl {
                scaled_grad[j] = grad_nl[j] / diag_scale[j];
            }

            let mut accepted = false;
            for _inner in 0..64 {
                if lambda > self.max_lambda {
                    break;
                }
                for r in 0..n_nl {
                    let inv_dr = 1.0 / diag_scale[r];
                    for c in 0..n_nl {
                        a_nl[(r, c)] = h_nl[(r, c)] * inv_dr / diag_scale[c];
                    }
                    a_nl[(r, r)] += lambda;
                }

                if !a_nl.iter().all(|v| v.is_finite()) {
                    return Err(FitError::NonFiniteEvaluation);
                }
                let svd = a_nl.clone().svd(true, true);
                let Ok(mut d_alpha) = svd.solve(&scaled_grad, 1e-14) else {
                    lambda *= nu;
                    nu *= 2.0;
                    continue;
                };
                for j in 0..n_nl {
                    d_alpha[j] /= diag_scale[j];
                }

                let nl_step_converged = d_alpha
                    .iter()
                    .zip(nl_free.iter())
                    .all(|(&da, &f_idx)| da.abs() <= self.xtol * (phi_vp[f_idx].abs() + self.xtol));
                if nl_step_converged {
                    termination = TerminationReason::StepTolerance;
                    accepted = true;
                    break;
                }

                phi_try.copy_from_slice(&phi_vp);
                for (c, &f_idx) in nl_free.iter().enumerate() {
                    phi_try[f_idx] += d_alpha[c];
                }

                let Ok((u_r_try, cost_try, state_try)) = project_linear(
                    &mut phi_try,
                    &mut vp_scratch,
                    &mut full_jw,
                    &mut full_rw,
                    &mut phi_mat,
                    &mut y_target,
                ) else {
                    lambda *= nu;
                    nu *= 2.0;
                    continue;
                };
                nfev += 2;
                njev += 1;

                let actual_red = cost - cost_try;
                let mut pred_red = 0.0_f64;
                for j in 0..n_nl {
                    let d2 = (diag_scale[j] * diag_scale[j]).max(1e-60);
                    pred_red =
                        d_alpha[j].mul_add(lambda.mul_add(d2 * d_alpha[j], grad_nl[j]), pred_red);
                }
                pred_red *= 0.5;

                if actual_red > 0.0 && pred_red > 0.0 {
                    let rho = actual_red / pred_red;
                    phi_vp.copy_from_slice(&phi_try);
                    u_r = u_r_try;
                    lin_state = state_try;
                    let prev_cost = cost;
                    cost = cost_try;
                    let factor = (1.0 - 2.0f64.mul_add(rho, -1.0).powi(3)).max(1.0 / 3.0);
                    lambda = (lambda * factor).max(1e-15);
                    nu = 2.0;
                    accepted = true;

                    let tol_scale = prev_cost.max(1e-30);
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

        // Build report directly on `vp_compiled` (physical linear coordinates + smooth
        // nonlinear coordinates) so BVLS boundary hits retain exact physical bound values
        // (`slot.lo` / `slot.hi`) without softplus round-trip drift, then restore original
        // linear bounds and project covariance onto the inactive-bound subspace per
        // O'Leary & Rust (2013).
        let mut report = build_report(
            &vp_compiled,
            problem,
            &mut vp_scratch,
            phi_vp,
            niter,
            nfev,
            njev,
            termination,
        )?;
        let mut active_free_cols = Vec::new();
        for (col, slot) in lin_slots.iter().enumerate() {
            let name = &compiled.mapping.names[slot.param_idx];
            if let Ok(entry) = report.params.get_mut(name.as_str()) {
                entry.min = slot.lo;
                entry.max = slot.hi;
                match lin_state[col] {
                    ActiveBound::Lower => entry.value = slot.lo,
                    ActiveBound::Upper => entry.value = slot.hi,
                    ActiveBound::Free => {}
                }
            }
            if lin_state[col] != ActiveBound::Free {
                if !report.at_boundary.iter().any(|n| n == name) {
                    report.at_boundary.push(name.clone());
                }
                active_free_cols.push(slot.free_idx);
            }
        }
        report.compiled.source_params = report.params.clone();
        if !active_free_cols.is_empty() {
            project_active_free_columns_covariance(&mut report, &active_free_cols, &vp_scratch);
        }
        report.cost_history = cost_history;
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use crate::expr::Model;
    use crate::models::{Gaussian, Linear};
    use crate::params::{Parameter, Parameters};

    use super::VarPro;

    /// Regression: a narrow nonlinear feature (`sigma = 1e-188`) produces finite `~1e188`
    /// Jacobian entries whose reduced nonlinear Gram matrix `J_vp^T J_vp` overflows to `inf`;
    /// VarPro must return `Err(FitError::NonFiniteEvaluation)` instead of panicking in SVD.
    #[test]
    fn overflowing_systems_return_error_instead_of_panicking() {
        let x = [0.0, 1.0e-188, -1.0e-188, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0];
        let y = [1.0, 2.0, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0];
        let model = Model::leaf(Gaussian::new("g1_"))
            + Model::leaf(Gaussian::new("g2_"))
            + Model::leaf(Linear::new("l_"));

        for bounded_linear in [false, true] {
            let mut params = Parameters::new();
            params
                .insert(Parameter::new("g1_amplitude", 2.0))
                .expect("distinct");
            params
                .insert(Parameter::new("g1_center", 0.0))
                .expect("distinct");
            params
                .insert(Parameter::new("g1_sigma", 1.0e-188))
                .expect("distinct");
            params
                .insert(Parameter::new("g2_amplitude", 2.0))
                .expect("distinct");
            params
                .insert(Parameter::new("g2_center", 1.0))
                .expect("distinct");
            params
                .insert(Parameter::new("g2_sigma", 1.0))
                .expect("distinct");
            let mut slope = Parameter::new("l_slope", 0.0);
            if bounded_linear {
                slope.bounds(0.0, 10.0).expect("valid bounds");
            }
            params.insert(slope).expect("distinct");
            params
                .insert(Parameter::new("l_intercept", 1.0))
                .expect("distinct");

            let solver = VarPro {
                max_iter: 5,
                ..VarPro::default()
            };
            let res = model.fit(&params, &x, &y).solver(solver).run();
            assert!(
                matches!(res, Err(crate::error::FitError::NonFiniteEvaluation)),
                "bounded_linear={bounded_linear}: expected NonFiniteEvaluation on overflowing VarPro system, got {res:?}"
            );
        }
    }
}
