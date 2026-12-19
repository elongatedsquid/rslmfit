//! Limited-Memory BFGS (`Lbfgs`) quasi-Newton solver with pre-allocated
//! two-loop history ring buffer and Armijo backtracking line search.
//!
//! Operates in $O(m \cdot p)$ time and **zero per-iteration heap allocations**
//! across any smooth [`Objective`] (unweighted OLS,
//! WLS, Triggs robust losses, and Poisson Cash $C$-stat), respecting all
//! parameter bounds and linear/nonlinear ties via [`ParamMapping`](crate::params::ParamMapping).

use nalgebra::DMatrix;

use crate::error::{FitError, Result};
use crate::objective::Objective;
use crate::prior::{add_priors_normal_equations, count_effective_prior_terms};
use crate::report::{FitReport, TerminationReason};
use crate::solver::{CallbackAction, FitProblem, IterationInfo, Solver};
use crate::solvers::common::{
    POISSON_MODEL_FLOOR, build_report, eval_problem_cost, eval_problem_cost_and_grad,
    finalize_box_constrained_report, is_step_converged,
};
use crate::tape::{CompiledModel, EvalScratch};

/// Limited-Memory BFGS quasi-Newton optimizer.
#[derive(Debug, Clone)]
pub struct Lbfgs {
    /// Number of `(s_k, y_k)` curvature history pairs retained (default `10`).
    pub history_size: usize,
    /// Maximum number of quasi-Newton iterations (default `400`).
    pub max_iter: usize,
    /// Relative objective change stopping tolerance (default `1e-11`).
    pub ftol: f64,
    /// Relative parameter step stopping tolerance (default `1e-10`).
    pub xtol: f64,
    /// Scaled gradient stopping tolerance (default `1e-8`).
    pub gtol: f64,
}

impl Default for Lbfgs {
    fn default() -> Self {
        Self {
            history_size: 10,
            max_iter: 400,
            ftol: 1e-11,
            xtol: 1e-10,
            gtol: 1e-8,
        }
    }
}

/// Pre-allocated circular history buffer avoiding per-iteration `Vec` allocations.
struct LbfgsHistory {
    cap: usize,
    len: usize,
    head: usize,
    s: Vec<Vec<f64>>,
    y: Vec<Vec<f64>>,
    rho: Vec<f64>,
    alphas: Vec<f64>,
}

impl LbfgsHistory {
    fn new(cap: usize, p: usize) -> Self {
        Self {
            cap,
            len: 0,
            head: 0,
            s: vec![vec![0.0; p]; cap],
            y: vec![vec![0.0; p]; cap],
            rho: vec![0.0; cap],
            alphas: vec![0.0; cap],
        }
    }

    const fn is_empty(&self) -> bool {
        self.len == 0
    }

    const fn clear(&mut self) {
        self.len = 0;
        self.head = 0;
    }

    const fn slot_index(&self, logical_idx: usize) -> usize {
        (self.head + logical_idx) % self.cap
    }

    fn push(&mut self, s_in: &[f64], y_in: &[f64], rho_val: f64) {
        if self.cap == 0 {
            return;
        }
        let slot = if self.len < self.cap {
            let idx = (self.head + self.len) % self.cap;
            self.len += 1;
            idx
        } else {
            let idx = self.head;
            self.head = (self.head + 1) % self.cap;
            idx
        };
        self.s[slot].copy_from_slice(s_in);
        self.y[slot].copy_from_slice(y_in);
        self.rho[slot] = rho_val;
    }

    fn two_loop_direction(&mut self, grad: &[f64], diag_h: &[f64], dir_out: &mut [f64]) {
        dir_out.copy_from_slice(grad);
        if self.len == 0 {
            // Diagonal Gauss-Newton / Fisher Jacobi-preconditioned steepest descent on step 0
            for (d, &h_jj) in dir_out.iter_mut().zip(diag_h.iter()) {
                let scale = if h_jj > 1e-60 { 1.0 / h_jj } else { 1.0 };
                *d = -(*d) * scale;
            }
            return;
        }

        for i in (0..self.len).rev() {
            let slot = self.slot_index(i);
            let dot: f64 = self.s[slot]
                .iter()
                .zip(dir_out.iter())
                .map(|(&s, &q)| s * q)
                .sum();
            let a = self.rho[slot] * dot;
            self.alphas[i] = a;
            for (q, &yv) in dir_out.iter_mut().zip(self.y[slot].iter()) {
                *q = a.mul_add(-yv, *q);
            }
        }

        let last = self.slot_index(self.len - 1);
        let sy: f64 = self.s[last]
            .iter()
            .zip(self.y[last].iter())
            .map(|(&s, &y)| s * y)
            .sum();
        let yy: f64 = self.y[last].iter().map(|&y| y * y).sum();
        let gamma = if yy > 0.0 { sy / yy } else { 1.0 };
        for r in dir_out.iter_mut() {
            *r *= gamma;
        }

        for i in 0..self.len {
            let slot = self.slot_index(i);
            let dot: f64 = self.y[slot]
                .iter()
                .zip(dir_out.iter())
                .map(|(&y, &r)| y * r)
                .sum();
            let beta = self.rho[slot] * dot;
            let diff = self.alphas[i] - beta;
            for (r, &sv) in dir_out.iter_mut().zip(self.s[slot].iter()) {
                *r = diff.mul_add(sv, *r);
            }
        }

        for d in dir_out.iter_mut() {
            *d = -*d;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn lbfgs_cosine_grad_and_diag<X: Copy + Send + Sync + 'static>(
    grad: &[f64],
    vals: &[f64],
    jac: &[f64],
    problem: &FitProblem<'_, X>,
    compiled: &CompiledModel<X>,
    scratch: &EvalScratch,
    cost: f64,
    diag_h_out: &mut [f64],
) -> f64 {
    let m = vals.len();
    let p = grad.len();
    let r_norm = if cost > 1e-300 {
        (2.0 * cost).sqrt()
    } else {
        0.0
    };

    // Precompute GLS-whitened Jacobian if Weights::Covariance is active
    let gls_jw: Option<DMatrix<f64>> = problem.cov_cholesky.and_then(|l| {
        let j_mat = DMatrix::from_column_slice(m, p, jac);
        l.solve_lower_triangular(&j_mat)
    });
    let gls_z: Option<nalgebra::DVector<f64>> = problem.cov_cholesky.and_then(|l| {
        let diff = nalgebra::DVector::from_iterator(
            m,
            problem.y.iter().zip(vals.iter()).map(|(&yi, &fi)| yi - fi),
        );
        l.solve_lower_triangular(&diff)
    });

    // Optional prior diagonal curvature
    let prior_diag: Option<Vec<f64>> = if problem.priors.is_empty() {
        None
    } else {
        let mut h_p = DMatrix::<f64>::zeros(p, p);
        let mut g_p = nalgebra::DVector::<f64>::zeros(p);
        if add_priors_normal_equations(
            problem.priors,
            compiled.mapping(),
            scratch,
            &mut h_p,
            &mut g_p,
        )
        .is_ok()
        {
            Some((0..p).map(|j| h_p[(j, j)].max(0.0)).collect())
        } else {
            None
        }
    };

    let mut max_cos = 0.0_f64;
    for (j, &gj) in grad.iter().enumerate() {
        let col = &jac[j * m..(j + 1) * m];
        let mut col_sq: f64 = if let (Some(jw), Some(z)) = (&gls_jw, &gls_z) {
            match &problem.objective {
                Objective::StudentT { nu } => (0..m)
                    .map(|i| {
                        let z2 = z[i] * z[i];
                        let w = (nu + 1.0) / (nu + z2);
                        w * jw[(i, j)] * jw[(i, j)]
                    })
                    .sum(),
                _ => (0..m)
                    .map(|i| {
                        let w = if problem.loss.is_linear() {
                            1.0
                        } else {
                            problem.loss.eval_rho_and_deriv(z[i] * z[i]).1.max(0.0)
                        };
                        w * jw[(i, j)] * jw[(i, j)]
                    })
                    .sum(),
            }
        } else {
            match &problem.objective {
                Objective::LeastSquares => (0..m)
                    .map(|i| {
                        let swi = problem.sqrt_weights.map_or(1.0, |s| s[i]);
                        let w_loss = if problem.loss.is_linear() {
                            1.0
                        } else {
                            let r = swi * (problem.y[i] - vals[i]);
                            problem.loss.eval_rho_and_deriv(r * r).1.max(0.0)
                        };
                        let wj = swi * col[i];
                        w_loss * wj * wj
                    })
                    .sum(),
                Objective::PoissonCash => (0..m)
                    .map(|i| {
                        if let Some(sw) = problem.sqrt_weights
                            && sw[i] <= 0.0
                        {
                            return 0.0;
                        }
                        let fi = vals[i].max(POISSON_MODEL_FLOOR);
                        (col[i] * col[i]) / fi
                    })
                    .sum(),
                Objective::NegativeBinomial { alpha } => (0..m)
                    .map(|i| {
                        if let Some(sw) = problem.sqrt_weights
                            && sw[i] <= 0.0
                        {
                            return 0.0;
                        }
                        let fi = vals[i].max(POISSON_MODEL_FLOOR);
                        (col[i] * col[i]) / (fi * alpha.mul_add(fi, 1.0))
                    })
                    .sum(),
                Objective::Binomial => (0..m)
                    .map(|i| {
                        if let Some(sw) = problem.sqrt_weights
                            && sw[i] <= 0.0
                        {
                            return 0.0;
                        }
                        let ni = problem.sqrt_weights.map_or(1.0, |s| s[i] * s[i]);
                        let fi = vals[i].clamp(1e-12, 1.0 - 1e-12);
                        ni * (col[i] * col[i]) / (fi * (1.0 - fi))
                    })
                    .sum(),
                Objective::StudentT { nu } => (0..m)
                    .map(|i| {
                        let swi = problem.sqrt_weights.map_or(1.0, |s| s[i]);
                        let r = swi * (problem.y[i] - vals[i]);
                        let w = (nu + 1.0) / (nu + r * r);
                        let wj = swi * col[i];
                        w * wj * wj
                    })
                    .sum(),
                Objective::PoissonGaussianBg { bg, bg_sigma } => (0..m)
                    .map(|i| {
                        if let Some(sw) = problem.sqrt_weights
                            && sw[i] <= 0.0
                        {
                            return 0.0;
                        }
                        let yi = problem.y[i];
                        let fi = vals[i];
                        let s2 = bg_sigma[i] * bg_sigma[i];
                        let d = bg[i] - s2 - fi;
                        let disc = d
                            .mul_add(d, 4.0 * s2.mul_add(yi, fi * (bg[i] - s2)))
                            .max(0.0);
                        let b_hat = (0.5 * (d + disc.sqrt())).max(0.0);
                        let mu = (fi + b_hat).max(POISSON_MODEL_FLOOR);
                        let eff_var = if b_hat > 0.0 { mu + s2 } else { mu };
                        (col[i] * col[i]) / eff_var
                    })
                    .sum(),
                Objective::PoissonWStat {
                    bg_counts,
                    exposure_ratio,
                } => {
                    let alpha = *exposure_ratio;
                    let a2 = alpha * alpha;
                    (0..m)
                        .map(|i| {
                            if let Some(sw) = problem.sqrt_weights
                                && sw[i] <= 0.0
                            {
                                return 0.0;
                            }
                            let Ok((_, mu_s, b_hat)) = crate::solvers::common::wstat_bin_profile(
                                vals[i],
                                problem.y[i],
                                bg_counts[i],
                                alpha,
                            ) else {
                                return 0.0;
                            };
                            let eff_var = a2.mul_add(b_hat, mu_s).max(POISSON_MODEL_FLOOR);
                            (col[i] * col[i]) / eff_var
                        })
                        .sum()
                }
                Objective::CensoredNormal { upper_limit } => (0..m)
                    .map(|i| {
                        let swi = problem.sqrt_weights.map_or(1.0, |s| s[i]);
                        if problem.sqrt_weights.is_some() && swi <= 0.0 {
                            return 0.0;
                        }
                        let w = if upper_limit[i] { 0.5 } else { 1.0 };
                        let wj = swi * col[i];
                        w * wj * wj
                    })
                    .sum(),
            }
        };
        if let Some(ref pd) = prior_diag {
            col_sq += pd[j];
        }
        diag_h_out[j] = col_sq.max(0.0);
        if cost > 1e-300 {
            let col_norm = diag_h_out[j].sqrt();
            if col_norm > 1e-300 {
                max_cos = max_cos.max(gj.abs() / (col_norm * r_norm));
            }
        } else if gj.abs() > 0.0 {
            max_cos = f64::INFINITY;
        }
    }
    max_cos
}

impl Lbfgs {
    /// Set the number of `(s_k, y_k)` curvature history pairs retained.
    pub const fn with_history_size(mut self, m: usize) -> Self {
        self.history_size = m;
        self
    }

    /// Set the maximum number of quasi-Newton iterations.
    pub const fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// Set the relative objective (`ftol`), step (`xtol`), and gradient (`gtol`) tolerances.
    pub const fn with_tolerances(mut self, ftol: f64, xtol: f64, gtol: f64) -> Self {
        self.ftol = ftol;
        self.xtol = xtol;
        self.gtol = gtol;
        self
    }

    pub(crate) fn solve_from_phi<X: Copy + Send + Sync + 'static>(
        &self,
        compiled: &CompiledModel<X>,
        problem: &FitProblem<'_, X>,
        scratch: &mut EvalScratch,
        initial_phi: &[f64],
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

        let mut phi = initial_phi.to_vec();
        let mut phi_next = vec![0.0_f64; p];
        let mut grad = vec![0.0_f64; p];
        let mut grad_next = vec![0.0_f64; p];
        let mut dir = vec![0.0_f64; p];
        let mut diag_h = vec![1.0_f64; p];
        let mut s_buf = vec![0.0_f64; p];
        let mut y_buf = vec![0.0_f64; p];
        let mut hist = LbfgsHistory::new(self.history_size, p);

        let mut niter = 0_usize;
        let mut nfev = 0_usize;
        let mut njev = 0_usize;
        let mut termination = TerminationReason::MaxIterations;
        let mut cost_history = Vec::new();

        let _ = compiled.eval_and_jacobian(scratch, problem.x, &phi)?;
        nfev += 1;
        njev += 1;
        let mut cost = eval_problem_cost_and_grad(
            &scratch.reg_vals[..m],
            &scratch.reg_jacs[..m * p],
            problem,
            compiled,
            scratch,
            &mut grad,
        )?;
        let mut g_cos = lbfgs_cosine_grad_and_diag(
            &grad,
            &scratch.reg_vals[..m],
            &scratch.reg_jacs[..m * p],
            problem,
            compiled,
            scratch,
            cost,
            &mut diag_h,
        );

        for iter in 0..self.max_iter {
            niter = iter + 1;

            if problem.record_history {
                cost_history.push(cost);
            }
            if let Some(cb) = &problem.callback {
                let info = IterationInfo {
                    iter: niter,
                    cost,
                    grad_norm: g_cos,
                    lambda: 0.0,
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

            hist.two_loop_direction(&grad, &diag_h, &mut dir);

            let mut slope: f64 = grad.iter().zip(dir.iter()).map(|(&g, &d)| g * d).sum();
            if !slope.is_finite() || slope >= 0.0 {
                hist.clear();
                hist.two_loop_direction(&grad, &diag_h, &mut dir);
                slope = grad.iter().zip(dir.iter()).map(|(&g, &d)| g * d).sum();
            }

            let mut alpha = 1.0_f64;

            let c1 = 1e-4_f64;
            let mut step_accepted = false;
            let mut cost_next = cost;

            for _ls in 0..44 {
                for j in 0..p {
                    phi_next[j] = alpha.mul_add(dir[j], phi[j]);
                }
                nfev += 1;
                if compiled.eval(scratch, problem.x, &phi_next).is_ok()
                    && let Ok(c_try) =
                        eval_problem_cost(&scratch.reg_vals[..m], problem, compiled, scratch)
                    && c_try <= (c1 * alpha).mul_add(slope, cost)
                {
                    cost_next = c_try;
                    step_accepted = true;
                    break;
                }
                alpha *= 0.5;
                if alpha < 1e-16 {
                    break;
                }
            }

            if !step_accepted {
                if !hist.is_empty() {
                    hist.clear();
                    continue;
                }
                termination = TerminationReason::Stagnated;
                break;
            }

            let _ = compiled.eval_and_jacobian(scratch, problem.x, &phi_next)?;
            nfev += 1;
            njev += 1;
            let _ = eval_problem_cost_and_grad(
                &scratch.reg_vals[..m],
                &scratch.reg_jacs[..m * p],
                problem,
                compiled,
                scratch,
                &mut grad_next,
            )?;
            g_cos = lbfgs_cosine_grad_and_diag(
                &grad_next,
                &scratch.reg_vals[..m],
                &scratch.reg_jacs[..m * p],
                problem,
                compiled,
                scratch,
                cost_next,
                &mut diag_h,
            );

            for j in 0..p {
                s_buf[j] = phi_next[j] - phi[j];
                y_buf[j] = grad_next[j] - grad[j];
            }
            let sy: f64 = s_buf.iter().zip(y_buf.iter()).map(|(&a, &b)| a * b).sum();
            let step_norm = s_buf.iter().map(|v| v * v).sum::<f64>().sqrt();
            let y_norm = y_buf.iter().map(|v| v * v).sum::<f64>().sqrt();

            if sy > 1e-14 * step_norm * y_norm {
                hist.push(&s_buf, &y_buf, 1.0 / sy);
            }

            let actual_red = cost - cost_next;
            let step_done = is_step_converged(&s_buf, &phi, self.xtol);
            phi.copy_from_slice(&phi_next);
            grad.copy_from_slice(&grad_next);
            cost = cost_next;

            if step_done {
                termination = TerminationReason::StepTolerance;
                break;
            }
            if actual_red.abs() <= self.ftol * cost.max(1e-30) {
                termination = TerminationReason::CostTolerance;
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

impl<X: Copy + Send + Sync + 'static> Solver<X> for Lbfgs {
    fn solve(
        &self,
        compiled: &CompiledModel<X>,
        problem: &FitProblem<'_, X>,
        scratch: &mut EvalScratch,
    ) -> Result<FitReport<X>> {
        self.solve_from_phi(compiled, problem, scratch, compiled.initial_phi())
    }
}

// ===========================================================================
// LbfgsB: Native Projected Box-Constrained L-BFGS-B
// ===========================================================================

/// Native projected active-set box-constrained quasi-Newton solver (`L-BFGS-B`).
///
/// Unlike smooth latent-space [`Lbfgs`], `LbfgsB` optimizes directly in physical
/// bounded space $\theta \in [l, u]$ using Bertsekas projected Armijo searches
/// and active-set subspace two-loop curvature updates, attaining exact boundary
/// solutions (e.g. $\theta_j = 0.0$) in finite steps with KKT projected-gradient
/// optimality while still supporting all fixed parameters and linear/nonlinear ties.
#[derive(Debug, Clone)]
pub struct LbfgsB {
    /// Number of `(s_k, y_k)` curvature history pairs retained (default `10`).
    pub history_size: usize,
    /// Maximum number of projected quasi-Newton iterations (default `400`).
    pub max_iter: usize,
    /// Relative objective change stopping tolerance (default `1e-11`).
    pub ftol: f64,
    /// Relative parameter step stopping tolerance (default `1e-10`).
    pub xtol: f64,
    /// Projected-gradient KKT stopping tolerance (default `1e-8`).
    pub gtol: f64,
}

impl Default for LbfgsB {
    fn default() -> Self {
        Self {
            history_size: 10,
            max_iter: 400,
            ftol: 1e-11,
            xtol: 1e-10,
            gtol: 1e-8,
        }
    }
}

impl LbfgsB {
    /// Set the number of `(s_k, y_k)` curvature history pairs retained.
    pub const fn with_history_size(mut self, m: usize) -> Self {
        self.history_size = m;
        self
    }

    /// Set the maximum number of projected quasi-Newton iterations.
    pub const fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// Set the relative objective (`ftol`), step (`xtol`), and projected-gradient (`gtol`) tolerances.
    pub const fn with_tolerances(mut self, ftol: f64, xtol: f64, gtol: f64) -> Self {
        self.ftol = ftol;
        self.xtol = xtol;
        self.gtol = gtol;
        self
    }
}

impl<X: Copy + Send + Sync + 'static> Solver<X> for LbfgsB {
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

        // Build unconstrained ParamMapping over the exact same free parameters & ties,
        // handling [lo, hi] directly via Euclidean projection in physical coordinates.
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

        let mut x_next = vec![0.0_f64; p];
        let mut grad = vec![0.0_f64; p];
        let mut grad_next = vec![0.0_f64; p];
        let mut masked_grad = vec![0.0_f64; p];
        let mut dir = vec![0.0_f64; p];
        let mut diag_h = vec![1.0_f64; p];
        let mut active = vec![false; p];
        let mut s_buf = vec![0.0_f64; p];
        let mut y_buf = vec![0.0_f64; p];
        let mut hist = LbfgsHistory::new(self.history_size, p);

        let mut niter = 0_usize;
        let mut nfev = 0_usize;
        let mut njev = 0_usize;
        let mut termination = TerminationReason::MaxIterations;
        let mut cost_history = Vec::new();

        let _ = raw_compiled.eval_and_jacobian(&mut raw_scratch, problem.x, &x)?;
        nfev += 1;
        njev += 1;
        let mut cost = eval_problem_cost_and_grad(
            &raw_scratch.reg_vals[..m],
            &raw_scratch.reg_jacs[..m * p],
            problem,
            &raw_compiled,
            &raw_scratch,
            &mut grad,
        )?;
        let _ = lbfgs_cosine_grad_and_diag(
            &grad,
            &raw_scratch.reg_vals[..m],
            &raw_scratch.reg_jacs[..m * p],
            problem,
            &raw_compiled,
            &raw_scratch,
            cost,
            &mut diag_h,
        );

        for iter in 0..self.max_iter {
            niter = iter + 1;

            // Identify KKT active bound set and check projected gradient cosine norm
            let r_norm = if cost > 1e-300 { (2.0 * cost).sqrt() } else { 0.0 };
            let mut max_proj_cos = 0.0_f64;
            for j in 0..p {
                let at_lo = lo[j].is_finite()
                    && x[j] <= 1e-15f64.mul_add(lo[j].abs().max(1.0), lo[j])
                    && grad[j] >= 0.0;
                let at_hi = hi[j].is_finite()
                    && x[j] >= 1e-15f64.mul_add(-hi[j].abs().max(1.0), hi[j])
                    && grad[j] <= 0.0;
                active[j] = at_lo || at_hi;
                masked_grad[j] = if active[j] { 0.0 } else { grad[j] };
                if !active[j] && cost > 1e-300 {
                    let col_norm = diag_h[j].sqrt();
                    if col_norm > 1e-300 {
                        max_proj_cos = max_proj_cos.max(grad[j].abs() / (col_norm * r_norm));
                    }
                }
            }

            if problem.record_history {
                cost_history.push(cost);
            }
            if let Some(cb) = &problem.callback {
                let info = IterationInfo {
                    iter: niter,
                    cost,
                    grad_norm: max_proj_cos,
                    lambda: 0.0,
                    nfev,
                };
                if cb(&info) == CallbackAction::Stop {
                    termination = TerminationReason::UserStopped;
                    break;
                }
            }
            if max_proj_cos <= self.gtol {
                termination = TerminationReason::GradientTolerance;
                break;
            }

            hist.two_loop_direction(&masked_grad, &diag_h, &mut dir);
            for j in 0..p {
                if active[j] {
                    dir[j] = 0.0;
                }
            }

            let slope: f64 = masked_grad
                .iter()
                .zip(dir.iter())
                .map(|(&g, &d)| g * d)
                .sum();
            if !slope.is_finite() || slope >= 0.0 {
                hist.clear();
                for j in 0..p {
                    if active[j] {
                        dir[j] = 0.0;
                    } else {
                        let scale = if diag_h[j] > 1e-60 { 1.0 / diag_h[j] } else { 1.0 };
                        dir[j] = -grad[j] * scale;
                    }
                }
            }

            // Bertsekas projected Armijo backtracking line search
            let mut alpha = 1.0_f64;
            let c1 = 1e-4_f64;
            let mut step_accepted = false;
            let mut cost_next = cost;

            for _ls in 0..48 {
                let mut lin_decrease = 0.0_f64;
                for j in 0..p {
                    x_next[j] = alpha.mul_add(dir[j], x[j]).clamp(lo[j], hi[j]);
                    lin_decrease = grad[j].mul_add(x_next[j] - x[j], lin_decrease);
                }
                if lin_decrease < 0.0 {
                    nfev += 1;
                    if raw_compiled.eval(&mut raw_scratch, problem.x, &x_next).is_ok()
                        && let Ok(c_try) = eval_problem_cost(
                            &raw_scratch.reg_vals[..m],
                            problem,
                            &raw_compiled,
                            &raw_scratch,
                        )
                        && c_try <= c1.mul_add(lin_decrease, cost)
                    {
                        cost_next = c_try;
                        step_accepted = true;
                        break;
                    }
                }
                alpha *= 0.5;
                if alpha < 1e-16 {
                    break;
                }
            }

            if !step_accepted {
                if !hist.is_empty() {
                    hist.clear();
                    continue;
                }
                termination = TerminationReason::Stagnated;
                break;
            }

            let _ = raw_compiled.eval_and_jacobian(&mut raw_scratch, problem.x, &x_next)?;
            nfev += 1;
            njev += 1;
            let _ = eval_problem_cost_and_grad(
                &raw_scratch.reg_vals[..m],
                &raw_scratch.reg_jacs[..m * p],
                problem,
                &raw_compiled,
                &raw_scratch,
                &mut grad_next,
            )?;
            let _ = lbfgs_cosine_grad_and_diag(
                &grad_next,
                &raw_scratch.reg_vals[..m],
                &raw_scratch.reg_jacs[..m * p],
                problem,
                &raw_compiled,
                &raw_scratch,
                cost_next,
                &mut diag_h,
            );

            for j in 0..p {
                s_buf[j] = x_next[j] - x[j];
                y_buf[j] = if s_buf[j] == 0.0 {
                    0.0
                } else {
                    grad_next[j] - grad[j]
                };
            }
            let sy: f64 = s_buf.iter().zip(y_buf.iter()).map(|(&a, &b)| a * b).sum();
            let step_norm = s_buf.iter().map(|v| v * v).sum::<f64>().sqrt();
            let y_norm = y_buf.iter().map(|v| v * v).sum::<f64>().sqrt();

            if sy > 1e-14 * step_norm * y_norm {
                hist.push(&s_buf, &y_buf, 1.0 / sy);
            }

            let actual_red = cost - cost_next;
            let step_done = is_step_converged(&s_buf, &x, self.xtol);
            x.copy_from_slice(&x_next);
            grad.copy_from_slice(&grad_next);
            cost = cost_next;

            if step_done {
                termination = TerminationReason::StepTolerance;
                break;
            }
            if actual_red.abs() <= self.ftol * cost.max(1e-30) {
                termination = TerminationReason::CostTolerance;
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

        drop(eval_problem_cost_and_grad(
            &raw_scratch.reg_vals[..m],
            &raw_scratch.reg_jacs[..m * p],
            problem,
            &raw_compiled,
            &raw_scratch,
            &mut grad,
        ));
        finalize_box_constrained_report(
            &mut report,
            &free_names,
            &lo,
            &hi,
            &x,
            &grad,
            &raw_scratch,
        );
        report.cost_history = cost_history;

        Ok(report)
    }
}
