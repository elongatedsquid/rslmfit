//! Sequential Quadratic Programming (`Sqp`) solver for general differentiable nonlinear
//! equality ($h(\theta) = 0$) and inequality ($c(\theta) \le 0$) [`Constraint`]s.
//!
//! At each iteration, linearizes the active constraints via exact forward-mode [`Dual`]
//! Jacobians, solves an active-set Gauss–Newton QP subproblem (with Powell-damped BFGS
//! Lagrangian curvature augmentation), and globalizes steps using an exact $\ell_1$ merit
//! function with second-order correction (SOC) against the Maratos effect (Nocedal &
//! Wright, Ch. 18). Achieves superlinear/quadratic local convergence on tightly coupled
//! nonlinear constraints (often 5–10× fewer evaluations than [`AugmentedLagrangian`](crate::AugmentedLagrangian)),
//! and projects the final covariance onto the active-constraint tangent nullspace.
//!
//! ## References
//! - Nocedal, J., & Wright, S. J. (2006). *Numerical Optimization* (2nd ed.), Ch. 18
//!   (*Sequential Quadratic Programming*), Springer.

use nalgebra::{Cholesky, DMatrix, DVector};

use crate::autodiff::Dual;
use crate::constraints::{Constraint, project_active_constraints_covariance};
use crate::error::{FitError, Result};
use crate::objective::Objective;
use crate::prior::count_effective_prior_terms;
use crate::report::{FitReport, TerminationReason};
use crate::solver::{CallbackAction, FitProblem, IterationInfo, Solver};
use crate::solvers::common::{
    add_priors_to_normal_eqs, assemble_normal_equations, assemble_problem_weighted_system,
    build_report, eval_problem_cost, is_step_converged, prior_row_count, priors_are_quadratic,
};
use crate::tape::{CompiledModel, EvalScratch};

/// Minimum fraction of current distance to a finite bound preserved per step.
const BOUNDARY_STEP_ETA: f64 = 0.1;

/// Sequential Quadratic Programming (`SQP`) solver for general nonlinear [`Constraint`]s.
#[derive(Debug, Clone)]
pub struct Sqp {
    /// Differentiable equality (`Eq`) and inequality (`Leq`) constraints.
    pub constraints: Vec<Constraint>,
    /// Maximum number of outer SQP iterations (default `200`).
    pub max_iter: usize,
    /// Relative cost change stopping tolerance (default `1e-10`).
    pub ftol: f64,
    /// Relative parameter step stopping tolerance (default `1e-10`).
    pub xtol: f64,
    /// KKT Lagrangian gradient stopping tolerance (default `1e-8`).
    pub gtol: f64,
    /// Maximum allowed constraint violation $\max_i \text{viol}_i$ at convergence (default `1e-8`).
    pub constraint_tol: f64,
}

impl Default for Sqp {
    fn default() -> Self {
        Self::new()
    }
}

impl Sqp {
    /// Construct an SQP solver with no constraints (add them via [`add_constraint`](Self::add_constraint)).
    pub const fn new() -> Self {
        Self {
            constraints: Vec::new(),
            max_iter: 200,
            ftol: 1e-10,
            xtol: 1e-10,
            gtol: 1e-8,
            constraint_tol: 1e-8,
        }
    }

    /// Append a differentiable equality or inequality [`Constraint`].
    pub fn add_constraint(mut self, constraint: Constraint) -> Self {
        self.constraints.push(constraint);
        self
    }

    /// Append multiple [`Constraint`]s.
    pub fn with_constraints(mut self, constraints: impl IntoIterator<Item = Constraint>) -> Self {
        self.constraints.extend(constraints);
        self
    }

    /// Set the maximum number of outer SQP iterations.
    pub const fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// Set the relative cost (`ftol`), step (`xtol`), and KKT Lagrangian gradient (`gtol`) tolerances.
    pub const fn with_tolerances(mut self, ftol: f64, xtol: f64, gtol: f64) -> Self {
        self.ftol = ftol;
        self.xtol = xtol;
        self.gtol = gtol;
        self
    }

    /// Set the feasibility tolerance for constraint violation (default `1e-8`).
    pub const fn with_constraint_tol(mut self, tol: f64) -> Self {
        self.constraint_tol = tol;
        self
    }
}

/// Evaluate all constraint values at the current decoded `scratch.theta`, reusing `buf`.
fn eval_constraint_values(
    constraints: &[Constraint],
    c_idxs: &[Vec<usize>],
    theta: &[f64],
    buf: &mut Vec<f64>,
    vals_out: &mut [f64],
) -> Result<()> {
    for (ci, (c, idxs)) in constraints.iter().zip(c_idxs.iter()).enumerate() {
        buf.clear();
        for &ti in idxs {
            buf.push(theta[ti]);
        }
        let v = c.inner().kernel.eval_f64(buf);
        if !v.is_finite() {
            return Err(FitError::NonFiniteEvaluation);
        }
        vals_out[ci] = v;
    }
    Ok(())
}

/// Evaluate all constraint values and exact latent-space Jacobians $J_c \in \mathbb{R}^{n_c \times p}$,
/// reusing `d_in`.
fn eval_constraints_and_jacobian(
    constraints: &[Constraint],
    c_idxs: &[Vec<usize>],
    scratch: &EvalScratch,
    d_in: &mut Vec<Dual>,
    vals_out: &mut [f64],
    jac_out: &mut DMatrix<f64>,
) -> Result<()> {
    let p = jac_out.ncols();
    let n_total = scratch.theta.len();
    for (ci, (c, idxs)) in constraints.iter().zip(c_idxs.iter()).enumerate() {
        d_in.resize(idxs.len(), Dual::constant(0.0));
        let mut val_ci = 0.0_f64;
        for f in 0..p {
            let col_off = f * n_total;
            for (slot, &ti) in idxs.iter().enumerate() {
                d_in[slot] = Dual::new(scratch.theta[ti], scratch.m_jac[col_off + ti]);
            }
            let res = c.inner().kernel.eval_dual(d_in);
            if !res.re.is_finite() || !res.eps.is_finite() {
                return Err(FitError::NonFiniteEvaluation);
            }
            if f == 0 {
                val_ci = res.re;
            }
            jac_out[(ci, f)] = res.eps;
        }
        vals_out[ci] = val_ci;
    }
    Ok(())
}

/// Compute `(max_viol, l1_viol)` over all constraints.
fn constraint_violations(constraints: &[Constraint], c_vals: &[f64]) -> (f64, f64) {
    let mut max_v = 0.0_f64;
    let mut l1_v = 0.0_f64;
    for (c, &v) in constraints.iter().zip(c_vals.iter()) {
        let viol = match c {
            Constraint::Eq(_) => v.abs(),
            Constraint::Leq(_) => v.max(0.0),
        };
        max_v = max_v.max(viol);
        l1_v += viol;
    }
    (max_v, l1_v)
}

/// Solve the equality-constrained KKT saddle-point system over active indices `working`:
/// `[H_reg, A_W^T; A_W, 0] [d; nu] = [g; -c_W]` via SVD (handles rank-deficient constraints cleanly).
fn solve_kkt_active(
    h_reg: &DMatrix<f64>,
    g: &DVector<f64>,
    c_vals: &[f64],
    c_jac: &DMatrix<f64>,
    working: &[usize],
) -> Option<(DVector<f64>, Vec<f64>)> {
    let p = g.len();
    let q = working.len();
    let dim = p + q;
    if dim == 0 {
        return None;
    }
    let mut kkt = DMatrix::<f64>::zeros(dim, dim);
    let mut rhs = DVector::<f64>::zeros(dim);

    for r in 0..p {
        rhs[r] = g[r];
        for c in 0..p {
            kkt[(r, c)] = h_reg[(r, c)];
        }
    }
    for (wi, &ci) in working.iter().enumerate() {
        rhs[p + wi] = -c_vals[ci];
        for j in 0..p {
            let a_ij = c_jac[(ci, j)];
            kkt[(p + wi, j)] = a_ij;
            kkt[(j, p + wi)] = a_ij;
        }
    }

    if !kkt.iter().all(|v| v.is_finite()) || !rhs.iter().all(|v| v.is_finite()) {
        return None;
    }
    let svd = kkt.svd(true, true);
    let s_max = svd
        .singular_values
        .iter()
        .copied()
        .fold(0.0_f64, f64::max);
    if !s_max.is_finite() || s_max <= 1e-300 {
        return None;
    }
    let sol = svd.solve(&rhs, s_max * 1e-13).ok()?;
    if !sol.iter().all(|v| v.is_finite()) {
        return None;
    }
    let d = sol.rows(0, p).into_owned();
    let nu: Vec<f64> = (0..q).map(|wi| sol[p + wi]).collect();
    Some((d, nu))
}

impl<X: Copy + Send + Sync + 'static> Solver<X> for Sqp {
    /// The covariance is projected onto the active-constraint nullspace in latent
    /// coordinates, which a bound-free recompute would discard.
    fn supports_unconstrained_covariance(&self) -> bool {
        false
    }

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

        let n_c = self.constraints.len();
        let c_idxs: Vec<Vec<usize>> = self
            .constraints
            .iter()
            .map(|c| {
                c.inner()
                    .inputs
                    .iter()
                    .map(|name| {
                        compiled
                            .mapping()
                            .index_of(name)
                            .ok_or_else(|| FitError::UnknownParameter(name.to_string()))
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;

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
        let mut h_reg = DMatrix::<f64>::zeros(p, p);
        let mut grad = DVector::<f64>::zeros(p);
        let mut c_vals = vec![0.0_f64; n_c];
        let mut c_vals_try = vec![0.0_f64; n_c];
        let mut c_jac = DMatrix::<f64>::zeros(n_c, p);
        let mut mults = vec![0.0_f64; n_c];
        let mut nu_full = vec![0.0_f64; n_c];
        let mut c_soc = vec![0.0_f64; n_c];
        let mut working: Vec<usize> = Vec::with_capacity(n_c);
        let mut phi = compiled.initial_phi().to_vec();
        let mut phi_try = vec![0.0_f64; p];
        let mut phi_soc = vec![0.0_f64; p];
        let mut dphi = DVector::<f64>::zeros(p);
        let mut g_lag = DVector::<f64>::zeros(p);
        let mut g_lag_prev = DVector::<f64>::zeros(p);
        let mut s_vec = DVector::<f64>::zeros(p);
        let mut y_lag = DVector::<f64>::zeros(p);
        let mut bs_vec = DVector::<f64>::zeros(p);
        let mut r_vec = DVector::<f64>::zeros(p);
        let mut c_in_buf: Vec<f64> = Vec::new();
        let mut d_in_buf: Vec<Dual> = Vec::new();

        // Powell-damped BFGS Hessian approximation B_lag for the Lagrangian (initialized from H_gn)
        let mut b_lag: Option<DMatrix<f64>> = None;
        let mut prev_phi: Option<Vec<f64>> = None;
        let mut prev_grad_obj: Option<DVector<f64>> = None;
        let mut prev_c_jac: Option<DMatrix<f64>> = None;

        let mut mu_merit = 10.0_f64;
        let mut reg_lam = 1e-6_f64;
        let mut niter = 0_usize;
        let mut nfev = 0_usize;
        let mut njev = 0_usize;
        let mut termination = TerminationReason::MaxIterations;
        let mut cost_history = Vec::new();

        for iter in 0..self.max_iter {
            niter = iter + 1;

            let _ = compiled.eval_and_jacobian(scratch, problem.x, &phi)?;
            nfev += 1;
            njev += 1;
            let vals = &scratch.reg_vals[..m];
            let jac = &scratch.reg_jacs[..m * p];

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

            eval_constraints_and_jacobian(
                &self.constraints,
                &c_idxs,
                scratch,
                &mut d_in_buf,
                &mut c_vals,
                &mut c_jac,
            )?;
            let (max_viol, l1_viol) = constraint_violations(&self.constraints, &c_vals);

            // Compute Lagrangian gradient: nabla L = -grad + J_c^T * mults (zero alloc)
            for j in 0..p {
                g_lag[j] = -grad[j];
            }
            for (ci, &lam_i) in mults.iter().enumerate() {
                if lam_i != 0.0 {
                    for j in 0..p {
                        g_lag[j] += lam_i * c_jac[(ci, j)];
                    }
                }
            }

            // Powell-damped BFGS update on full Lagrangian Hessian B_lag (Nocedal & Wright Alg. 18.3)
            if n_c > 0 {
                if let (Some(p_prev), Some(g_obj_prev), Some(jc_prev), Some(b_cur)) =
                    (&prev_phi, &prev_grad_obj, &prev_c_jac, b_lag.as_mut())
                {
                    for j in 0..p {
                        s_vec[j] = phi[j] - p_prev[j];
                    }
                    if s_vec.norm() > 1e-14 {
                        // Evaluate both Lagrangian gradients at the SAME current multipliers `mults`
                        for j in 0..p {
                            g_lag_prev[j] = -g_obj_prev[j];
                        }
                        for (ci, &lam_i) in mults.iter().enumerate() {
                            if lam_i != 0.0 {
                                for j in 0..p {
                                    g_lag_prev[j] += lam_i * jc_prev[(ci, j)];
                                }
                            }
                        }
                        for j in 0..p {
                            y_lag[j] = g_lag[j] - g_lag_prev[j];
                        }
                        b_cur.mul_to(&s_vec, &mut bs_vec);
                        let s_bs = s_vec.dot(&bs_vec);
                        if s_bs > 1e-20 {
                            let s_y = s_vec.dot(&y_lag);
                            let theta_p = if s_y >= 0.2 * s_bs {
                                1.0
                            } else {
                                (0.8 * s_bs) / (s_bs - s_y).max(1e-30)
                            };
                            for j in 0..p {
                                r_vec[j] = theta_p * y_lag[j] + (1.0 - theta_p) * bs_vec[j];
                            }
                            let s_r = s_vec.dot(&r_vec);
                            if s_r > 1e-20
                                && r_vec.iter().all(|v| v.is_finite())
                                && bs_vec.iter().all(|v| v.is_finite())
                            {
                                let inv_sr = 1.0 / s_r;
                                let inv_sbs = 1.0 / s_bs;
                                for r in 0..p {
                                    for c in 0..p {
                                        b_cur[(r, c)] += r_vec[r] * r_vec[c] * inv_sr
                                            - bs_vec[r] * bs_vec[c] * inv_sbs;
                                    }
                                }
                            }
                        }
                    }
                } else {
                    b_lag = Some(h_mat.clone());
                }
                prev_phi = Some(phi.clone());
                prev_grad_obj = Some(grad.clone());
                prev_c_jac = Some(c_jac.clone());
            }

            // KKT optimality residual (ignoring active bound KKT directions)
            let mut kkt_grad = 0.0_f64;
            for j in 0..p {
                if !compiled
                    .mapping()
                    .is_free_active_bound_kkt(j, phi[j], -g_lag[j])
                {
                    kkt_grad = kkt_grad.max(g_lag[j].abs());
                }
            }
            let grad_scale = grad.amax().max(1.0);
            let rel_kkt = kkt_grad / grad_scale;

            if problem.record_history {
                cost_history.push(cost);
            }
            if let Some(cb) = &problem.callback {
                let info = IterationInfo {
                    iter: niter,
                    cost,
                    grad_norm: rel_kkt.max(max_viol),
                    lambda: mu_merit,
                    nfev,
                };
                if cb(&info) == CallbackAction::Stop {
                    termination = TerminationReason::UserStopped;
                    break;
                }
            }

            if max_viol <= self.constraint_tol && rel_kkt <= self.gtol && iter > 0 {
                termination = TerminationReason::GradientTolerance;
                break;
            }

            // Build regularized SPD Hessian for the QP subproblem
            let h_base = b_lag.as_ref().unwrap_or(&h_mat);
            let h_diag_max = (0..p)
                .map(|j| h_base[(j, j)].abs())
                .fold(1.0_f64, f64::max);
            for r in 0..p {
                for c in 0..p {
                    h_reg[(r, c)] = 0.5 * (h_base[(r, c)] + h_base[(c, r)]);
                }
                let cur_ratio = compiled.mapping().free_bound_curvature_ratio(r, phi[r]);
                let bound_curv = (-grad[r] * cur_ratio).max(0.0);
                h_reg[(r, r)] += bound_curv + reg_lam * h_diag_max;
            }
            // Fast Cholesky SPD check (O(p^3/3)): skip expensive symmetric_eigen + 2 matmuls
            // whenever H_reg is already strictly positive definite above ev_floor.
            let ev_floor = (reg_lam * h_diag_max).max(1e-10);
            let already_spd = Cholesky::new(h_reg.clone()).is_some_and(|chol| {
                let l_dirty = chol.l_dirty();
                let min_diag = ev_floor.sqrt();
                (0..p).all(|i| l_dirty[(i, i)] >= min_diag)
            });
            if !already_spd {
                let eig_h = h_reg.clone().symmetric_eigen();
                if eig_h.eigenvalues.iter().any(|&ev| ev < ev_floor) {
                    let ev_pos = DVector::from_iterator(
                        p,
                        eig_h.eigenvalues.iter().map(|&ev| ev.max(ev_floor)),
                    );
                    h_reg = &eig_h.eigenvectors
                        * DMatrix::from_diagonal(&ev_pos)
                        * eig_h.eigenvectors.transpose();
                }
            }

            // Active-set working set: all Eq + active/violated Leq
            working.clear();
            for (ci, c) in self.constraints.iter().enumerate() {
                match c {
                    Constraint::Eq(_) => working.push(ci),
                    Constraint::Leq(_) => {
                        if c_vals[ci] >= -1e-7 || mults[ci] > 0.0 {
                            working.push(ci);
                        }
                    }
                }
            }

            nu_full.fill(0.0);
            let mut solved_qp = false;
            for _ws_iter in 0..(2 * n_c + 4) {
                let Some((d_cand, nu_w)) =
                    solve_kkt_active(&h_reg, &grad, &c_vals, &c_jac, &working)
                else {
                    break;
                };

                // Check for any newly violated inactive Leq constraint
                let mut worst_inact: Option<(usize, f64)> = None;
                for (ci, c) in self.constraints.iter().enumerate() {
                    if matches!(c, Constraint::Leq(_)) && !working.contains(&ci) {
                        let pred_c = c_vals[ci] + (0..p).map(|j| c_jac[(ci, j)] * d_cand[j]).sum::<f64>();
                        if pred_c > 1e-8 && worst_inact.is_none_or(|(_, wv)| pred_c > wv) {
                            worst_inact = Some((ci, pred_c));
                        }
                    }
                }
                if let Some((add_ci, _)) = worst_inact {
                    working.push(add_ci);
                    continue;
                }

                // Check for any active Leq constraint with negative multiplier (dual infeasible)
                let mut worst_neg: Option<(usize, f64)> = None;
                for (wi, &ci) in working.iter().enumerate() {
                    if matches!(self.constraints[ci], Constraint::Leq(_))
                        && nu_w[wi] < -1e-10
                        && worst_neg.is_none_or(|(_, wn)| nu_w[wi] < wn)
                    {
                        worst_neg = Some((wi, nu_w[wi]));
                    }
                }
                if let Some((drop_wi, _)) = worst_neg {
                    working.remove(drop_wi);
                    continue;
                }

                dphi.copy_from(&d_cand);
                nu_full.fill(0.0);
                for (wi, &ci) in working.iter().enumerate() {
                    nu_full[ci] = match self.constraints[ci] {
                        Constraint::Eq(_) => nu_w[wi],
                        Constraint::Leq(_) => nu_w[wi].max(0.0),
                    };
                }
                solved_qp = true;
                break;
            }

            if !solved_qp {
                reg_lam = (reg_lam * 10.0).min(1e12);
                if reg_lam >= 1e12 {
                    termination = TerminationReason::Stagnated;
                    break;
                }
                continue;
            }

            let _ = compiled.mapping().clip_step_to_boundary(
                &phi,
                dphi.as_mut_slice(),
                BOUNDARY_STEP_ETA,
            );

            if is_step_converged(dphi.as_slice(), &phi, self.xtol)
                && max_viol <= self.constraint_tol
            {
                mults.copy_from_slice(&nu_full);
                termination = TerminationReason::StepTolerance;
                break;
            }

            // Update l1 merit weight mu_merit > ||nu||_inf
            let max_nu = nu_full.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            if mu_merit < max_nu * 1.5 + 1.0 {
                mu_merit = (max_nu * 2.0 + 1.0).min(1e12);
            }
            let merit0 = cost + mu_merit * l1_viol;
            let g_dot_d: f64 = (0..p).map(|j| grad[j] * dphi[j]).sum();
            let dir_deriv = -g_dot_d - mu_merit * l1_viol;

            // Backtracking line search on l1 merit (with second-order correction at alpha = 1)
            let mut alpha = 1.0_f64;
            let mut accepted = false;
            for ls_step in 0..24 {
                for j in 0..p {
                    phi_try[j] = phi[j] + alpha * dphi[j];
                }
                if compiled.eval(scratch, problem.x, &phi_try).is_ok() {
                    nfev += 1;
                    if let Ok(c_try) =
                        eval_problem_cost(&scratch.reg_vals[..m], problem, compiled, scratch)
                        && eval_constraint_values(
                            &self.constraints,
                            &c_idxs,
                            &scratch.theta,
                            &mut c_in_buf,
                            &mut c_vals_try,
                        )
                        .is_ok()
                    {
                        let (_, l1_try) = constraint_violations(&self.constraints, &c_vals_try);
                        let merit_try = c_try + mu_merit * l1_try;
                        let armijo_rhs = merit0 + 1e-4 * alpha * dir_deriv.min(0.0);
                        if merit_try <= armijo_rhs || (l1_try < 0.9 * l1_viol && merit_try < merit0)
                        {
                            phi.copy_from_slice(&phi_try);
                            for ci in 0..n_c {
                                mults[ci] = (1.0 - alpha) * mults[ci] + alpha * nu_full[ci];
                            }
                            reg_lam = (reg_lam * 0.5).max(1e-12);
                            accepted = true;
                            let tol_scale = merit0.abs().max(1e-30);
                            if (merit0 - merit_try).abs() <= self.ftol * tol_scale
                                && l1_try <= self.constraint_tol
                                && rel_kkt <= self.gtol.sqrt()
                            {
                                termination = TerminationReason::CostTolerance;
                            }
                            break;
                        }

                        // Second-order correction (SOC) on first rejected full step when constraints curved
                        if ls_step == 0 && !working.is_empty() && l1_try > l1_viol {
                            c_soc.copy_from_slice(&c_vals_try);
                            for &ci in &working {
                                c_soc[ci] = c_vals_try[ci]
                                    - (0..p).map(|j| c_jac[(ci, j)] * dphi[j]).sum::<f64>();
                            }
                            if let Some((d_soc, _)) =
                                solve_kkt_active(&h_reg, &grad, &c_soc, &c_jac, &working)
                            {
                                let mut d_soc_clipped = d_soc;
                                let _ = compiled.mapping().clip_step_to_boundary(
                                    &phi,
                                    d_soc_clipped.as_mut_slice(),
                                    BOUNDARY_STEP_ETA,
                                );
                                for j in 0..p {
                                    phi_soc[j] = phi[j] + d_soc_clipped[j];
                                }
                                if compiled.eval(scratch, problem.x, &phi_soc).is_ok() {
                                    nfev += 1;
                                    if let Ok(c_s) = eval_problem_cost(
                                        &scratch.reg_vals[..m],
                                        problem,
                                        compiled,
                                        scratch,
                                    ) && eval_constraint_values(
                                        &self.constraints,
                                        &c_idxs,
                                        &scratch.theta,
                                        &mut c_in_buf,
                                        &mut c_vals_try,
                                    )
                                    .is_ok()
                                    {
                                        let (_, l1_s) = constraint_violations(
                                            &self.constraints,
                                            &c_vals_try,
                                        );
                                        let merit_s = c_s + mu_merit * l1_s;
                                        if merit_s < merit0 {
                                            phi.copy_from_slice(&phi_soc);
                                            mults.copy_from_slice(&nu_full);
                                            reg_lam = (reg_lam * 0.5).max(1e-12);
                                            accepted = true;
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                alpha *= 0.5;
            }

            if !accepted {
                reg_lam = (reg_lam * 10.0).min(1e12);
                if reg_lam >= 1e12 {
                    termination = TerminationReason::Stagnated;
                    break;
                }
            }
            if !matches!(termination, TerminationReason::MaxIterations) {
                break;
            }
        }

        // Final evaluation for exact constraint values & covariance projection
        let _ = compiled.eval_and_jacobian(scratch, problem.x, &phi)?;
        drop(eval_constraint_values(
            &self.constraints,
            &c_idxs,
            &scratch.theta,
            &mut c_in_buf,
            &mut c_vals,
        ));
        let (final_viol, _) = constraint_violations(&self.constraints, &c_vals);
        if final_viol > self.constraint_tol
            && !matches!(termination, TerminationReason::UserStopped)
        {
            termination = TerminationReason::MaxIterations;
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

        project_active_constraints_covariance(
            &mut report,
            &self.constraints,
            &mults,
            &c_vals,
            compiled,
            problem,
            scratch,
        )?;

        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Model, ParamLinearity, ParamSpec, Weights, constraint_expr, dual_component};

    #[test]
    fn sqp_solves_hs14_and_circle_constrained_rosenbrock() {
        // 1. Hock-Schittkowski HS14: min (x1 - 2)^2 + (x2 - 1)^2
        //    s.t. x1 - 2*x2 + 1 = 0,  x1^2/4 + x2^2 - 1 <= 0
        //    Exact optimum: x1 = (sqrt(7) - 1)/2 ~ 0.8228756555, x2 = (sqrt(7) + 1)/4 ~ 0.9114378278
        let comp = dual_component!(
            "hs_",
            "HS14",
            [
                ParamSpec::new("x1", 2.0, ParamLinearity::Nonlinear),
                ParamSpec::new("x2", 2.0, ParamLinearity::Nonlinear),
            ],
            |x: f64, p| {
                if (x as usize) == 0 {
                    p[0] - S::constant(2.0)
                } else {
                    p[1] - S::constant(1.0)
                }
            }
        );
        let model = Model::leaf(comp.clone());
        let params = model.make_params().unwrap();
        let c_eq = constraint_expr!(
            eq [comp.param("x1"), comp.param("x2")] => |x1, x2| x1 - S::constant(2.0) * x2 + S::constant(1.0)
        );
        let c_leq = constraint_expr!(
            leq [comp.param("x1"), comp.param("x2")] => |x1, x2| {
                S::constant(0.25) * x1 * x1 + x2 * x2 - S::constant(1.0)
            }
        );
        let rep = model
            .fit(&params, &[0.0, 1.0], &[0.0, 0.0])
            .weights(Weights::Unweighted)
            .solver(Sqp::new().add_constraint(c_eq).add_constraint(c_leq))
            .run()
            .unwrap();
        assert!(rep.converged(), "SQP HS14 failed: {:?}", rep.termination);
        let x1 = rep.value(comp.param("x1")).unwrap();
        let x2 = rep.value(comp.param("x2")).unwrap();
        let x1_ref = (7.0_f64.sqrt() - 1.0) / 2.0;
        let x2_ref = (7.0_f64.sqrt() + 1.0) / 4.0;
        assert!((x1 - x1_ref).abs() < 1e-6, "x1={x1} vs {x1_ref}");
        assert!((x2 - x2_ref).abs() < 1e-6, "x2={x2} vs {x2_ref}");
        assert!((x1 - 2.0 * x2 + 1.0).abs() < 1e-7);
        assert!(0.25 * x1 * x1 + x2 * x2 - 1.0 <= 1e-7);

        // 2. Circle-constrained Rosenbrock: x1^2 + x2^2 <= 1.0
        let rosen = dual_component!(
            "r_",
            "Rosenbrock",
            [
                ParamSpec::new("x1", 0.0, ParamLinearity::Nonlinear),
                ParamSpec::new("x2", 0.0, ParamLinearity::Nonlinear),
            ],
            |x: f64, p| {
                if (x as usize) == 0 {
                    S::constant(10.0) * (p[1] - p[0] * p[0])
                } else {
                    S::constant(1.0) - p[0]
                }
            }
        );
        let rmod = Model::leaf(rosen.clone());
        let rparams = rmod.make_params().unwrap();
        let disk = constraint_expr!(
            leq [rosen.param("x1"), rosen.param("x2")] => |x1, x2| x1 * x1 + x2 * x2 - S::constant(1.0)
        );
        let rrep = rmod
            .fit(&rparams, &[0.0, 1.0], &[0.0, 0.0])
            .weights(Weights::Unweighted)
            .solver(Sqp::new().add_constraint(disk))
            .run()
            .unwrap();
        assert!(rrep.converged(), "SQP disk Rosenbrock failed: {:?}", rrep.termination);
        let rx1 = rrep.value(rosen.param("x1")).unwrap();
        let rx2 = rrep.value(rosen.param("x2")).unwrap();
        assert!((rx1 * rx1 + rx2 * rx2 - 1.0).abs() < 1e-6);
        assert!((rx1 - 0.786_415).abs() < 1e-4, "rx1={rx1}");
        assert!((rx2 - 0.617_698).abs() < 1e-4, "rx2={rx2}");
    }
}
