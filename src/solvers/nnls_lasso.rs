//! Fast Iterative Shrinkage-Thresholding (`FISTA`) and Active-Set Gauss–Newton solver (`NnlsLasso`).
//!
//! Solves Non-Negative Least Squares (`NNLS`), Bounded-Variable Least Squares
//! (`BVLS`), $L_1$-sparse `LASSO`, and `Elastic-Net` spectral/basis unfolding across any
//! smooth [`Objective`](crate::objective::Objective).
//!
//! Minimizes directly in physical parameter coordinates (avoiding asymptotic softplus/sigmoid
//! boundary drift so sparse/clamped amplitudes hit exact floating-point `0.0`):
//!
//! $$\min_{\mathbf{lo} \le \boldsymbol{\theta} \le \mathbf{hi}} \; E_{\text{smooth}}(\boldsymbol{\theta}) + \lambda_1 \sum_{j \in \mathcal{P}} |\theta_j| + \frac{\lambda_2}{2} \sum_{j \in \mathcal{P}} \theta_j^2$$
//!
//! Combines:
//! 1. Beck & Teboulle (2009) backtracking proximal-gradient `FISTA` with exact box + $L_1$
//!    soft-thresholding proximal operator,
//! 2. O'Donoghue & Candès (2015) adaptive gradient-momentum restart for linear convergence
//!    on locally strongly convex basins, and
//! 3. Optional active-support Gauss–Newton / Fisher subproblem polish + inactive-support
//!    covariance projection.
//!
//! # References
//! - Beck, A., & Teboulle, M. (2009), *"A fast iterative shrinkage-thresholding algorithm for
//!   linear inverse problems"*, *SIAM J. Imaging Sci.* 2(1), 183–202
//!   (<https://doi.org/10.1137/080716542>).
//! - O'Donoghue, B., & Candès, E. (2015), *"Adaptive restart for accelerated gradient schemes"*,
//!   *Found. Comput. Math.* 15(3), 715–732 (<https://doi.org/10.1007/s10208-013-9150-3>).

use std::collections::BTreeSet;

use nalgebra::{DMatrix, DVector};

use crate::error::{FitError, Result};
use crate::params::{BoundTransform, ParamKey, ParamRole};
use crate::prior::count_effective_prior_terms;
use crate::report::{FitReport, TerminationReason};
use crate::solver::{CallbackAction, FitProblem, IterationInfo, Solver};
use crate::solvers::common::{
    add_priors_to_normal_eqs, assemble_problem_weighted_system, build_report, eval_problem_cost,
    eval_problem_cost_and_grad, prior_row_count, priors_are_quadratic,
    project_active_free_columns_covariance,
};
use crate::tape::{CompiledModel, EvalScratch};

/// Proximal `FISTA` + active-support Gauss–Newton solver for `NNLS`, `LASSO`, and `Elastic-Net`.
#[derive(Debug, Clone)]
pub struct NnlsLasso {
    /// Non-negative $L_1$ sparsity penalty weight $\lambda_1 \ge 0$ (default `0.0` = pure NNLS/BVLS).
    pub l1_lambda: f64,
    /// Non-negative $L_2$ ridge penalty weight $\lambda_2 \ge 0$ (default `0.0`).
    pub l2_lambda: f64,
    /// Optional subset of parameter names subject to `l1_lambda` / `l2_lambda`
    /// (`None` penalizes all free parameters).
    pub penalized_params: Option<BTreeSet<String>>,
    /// Maximum outer FISTA iterations (default `2000`).
    pub max_iter: usize,
    /// Relative total objective reduction stopping tolerance (default `1e-11`).
    pub ftol: f64,
    /// Relative parameter step stopping tolerance (default `1e-11`).
    pub xtol: f64,
    /// Proximal gradient mapping infinity-norm stopping tolerance (default `1e-9`).
    pub gtol: f64,
    /// Run damped active-support Gauss–Newton / Fisher polish after FISTA identifies the
    /// active non-zero support (default `true`).
    pub polish_active_set: bool,
}

impl Default for NnlsLasso {
    fn default() -> Self {
        Self {
            l1_lambda: 0.0,
            l2_lambda: 0.0,
            penalized_params: None,
            max_iter: 2000,
            ftol: 1e-11,
            xtol: 1e-11,
            gtol: 1e-9,
            polish_active_set: true,
        }
    }
}

impl NnlsLasso {
    /// Construct an [`NnlsLasso`] solver with $L_1$ sparsity weight `l1_lambda >= 0.0`.
    #[must_use]
    pub fn new(l1_lambda: f64) -> Self {
        Self {
            l1_lambda,
            ..Self::default()
        }
    }

    /// Construct a pure Non-Negative / Bounded-Variable solver (`l1_lambda = 0.0, l2_lambda = 0.0`).
    #[must_use]
    pub fn nnls() -> Self {
        Self::default()
    }

    /// Construct an Elastic-Net solver combining `l1_lambda >= 0.0` sparsity and `l2_lambda >= 0.0` ridge.
    #[must_use]
    pub fn elastic_net(l1_lambda: f64, l2_lambda: f64) -> Self {
        Self {
            l1_lambda,
            l2_lambda,
            ..Self::default()
        }
    }

    /// Restrict `l1_lambda` and `l2_lambda` penalties to a specific subset of parameters
    /// (leaving background or nonlinear shape parameters unpenalized).
    #[must_use]
    pub fn with_penalized_params<I, K>(mut self, keys: I) -> Self
    where
        I: IntoIterator<Item = K>,
        K: ParamKey,
    {
        let set: BTreeSet<String> = keys
            .into_iter()
            .map(|k| k.as_param_name().to_owned())
            .collect();
        self.penalized_params = Some(set);
        self
    }

    /// Set the maximum FISTA iteration count.
    #[must_use]
    pub const fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// Set relative cost (`ftol`), step (`xtol`), and proximal-gradient (`gtol`) tolerances.
    #[must_use]
    pub const fn with_tolerances(mut self, ftol: f64, xtol: f64, gtol: f64) -> Self {
        self.ftol = ftol;
        self.xtol = xtol;
        self.gtol = gtol;
        self
    }

    /// Enable or disable post-FISTA active-support Gauss–Newton polishing.
    #[must_use]
    pub const fn with_active_set_polish(mut self, enabled: bool) -> Self {
        self.polish_active_set = enabled;
        self
    }
}

#[inline]
fn prox_box_l1(z: f64, thresh: f64, lo: f64, hi: f64) -> f64 {
    let shrunk = if thresh > 0.0 {
        if z > thresh {
            z - thresh
        } else if z < -thresh {
            z + thresh
        } else {
            0.0
        }
    } else {
        z
    };
    let clamped = shrunk.clamp(lo, hi);
    if clamped == 0.0 { 0.0 } else { clamped }
}

#[inline]
fn eval_l1_penalty(x: &[f64], is_pen: &[bool], l1: f64) -> f64 {
    if l1 == 0.0 {
        return 0.0;
    }
    let mut s = 0.0_f64;
    for (xj, &pen) in x.iter().zip(is_pen.iter()) {
        if pen {
            s += xj.abs();
        }
    }
    l1 * s
}

#[inline]
fn eval_l2_penalty(x: &[f64], is_pen: &[bool], l2: f64) -> f64 {
    if l2 == 0.0 {
        return 0.0;
    }
    let mut s = 0.0_f64;
    for (&xj, &pen) in x.iter().zip(is_pen.iter()) {
        if pen {
            s = xj.mul_add(xj, s);
        }
    }
    0.5 * l2 * s
}

impl<X: Copy + Send + Sync + 'static> Solver<X> for NnlsLasso {
    /// NnlsLasso projects covariance onto the strictly active (non-L1-zeroed) support,
    /// which a plain bound-free recompute would discard.
    fn supports_unconstrained_covariance(&self) -> bool {
        false
    }

    fn solve(
        &self,
        compiled: &CompiledModel<X>,
        problem: &FitProblem<'_, X>,
        _scratch: &mut EvalScratch,
    ) -> Result<FitReport<X>> {
        if !self.l1_lambda.is_finite() || self.l1_lambda < 0.0 {
            return Err(FitError::InvalidConfig(
                "NnlsLasso requires finite l1_lambda >= 0.0",
            ));
        }
        if !self.l2_lambda.is_finite() || self.l2_lambda < 0.0 {
            return Err(FitError::InvalidConfig(
                "NnlsLasso requires finite l2_lambda >= 0.0",
            ));
        }
        let m = problem.x.len();
        let p = compiled.n_free();
        if p == 0 {
            return Err(FitError::NoFreeParameters);
        }
        let has_reg = (self.l1_lambda > 0.0 || self.l2_lambda > 0.0)
            && self.penalized_params.as_ref().is_none_or(|s| !s.is_empty());
        let n_eff_priors =
            count_effective_prior_terms(problem.priors) + if has_reg { p } else { 0 };
        if m + n_eff_priors < p {
            return Err(FitError::NotEnoughData {
                data_points: m,
                free_params: p,
            });
        }

        // Extract physical box bounds [lo, hi] and compile a physical-space tape `raw_compiled`
        // (matching `Trf` and `LbfgsB`) so bounds and L1 soft-thresholding act directly on theta!
        let mut lo = vec![f64::NEG_INFINITY; p];
        let mut hi = vec![f64::INFINITY; p];
        let mut free_names = Vec::with_capacity(p);
        let mut is_penalized = vec![true; p];
        let mut raw_params = compiled.source_params().clone();

        for (free_idx, &param_idx) in compiled.mapping.free_to_param.iter().enumerate() {
            let name = compiled.mapping.names[param_idx].clone();
            if let Some(ref pen_set) = self.penalized_params {
                is_penalized[free_idx] = pen_set.contains(&name);
            }
            if let ParamRole::Free { transform, .. } = compiled.mapping.roles[param_idx] {
                match transform {
                    BoundTransform::Unconstrained => {}
                    BoundTransform::Lower(a) => lo[free_idx] = a,
                    BoundTransform::Upper(b) => hi[free_idx] = b,
                    BoundTransform::Box { min, max } => {
                        lo[free_idx] = min;
                        hi[free_idx] = max;
                    }
                }
            }
            if let Ok(entry) = raw_params.get_mut(name.as_str()) {
                entry.value = entry.value.clamp(lo[free_idx], hi[free_idx]);
                entry.min = f64::NEG_INFINITY;
                entry.max = f64::INFINITY;
            }
            free_names.push(name);
        }

        let raw_compiled = compiled.source_model.compile(&raw_params)?;
        let mut raw_scratch = EvalScratch::new(&raw_compiled, m);
        let mut x: Vec<f64> = raw_compiled
            .initial_phi()
            .iter()
            .enumerate()
            .map(|(j, &v)| v.clamp(lo[j], hi[j]))
            .collect();
        let mut y = x.clone();
        let mut x_next = x.clone();
        let mut g_smooth = vec![0.0_f64; p];

        let mut nfev = 0_usize;
        let mut njev = 0_usize;
        let mut niter = 0_usize;
        let mut termination = TerminationReason::MaxIterations;
        let mut cost_history = Vec::new();

        // Estimate initial Lipschitz constant L via column-Frobenius / power-iteration bound on J_w.
        let _ = raw_compiled.eval_and_jacobian(&mut raw_scratch, problem.x, &x)?;
        nfev += 1;
        njev += 1;
        let quad_priors = priors_are_quadratic(problem.priors);
        let n_prior_rows = if quad_priors {
            prior_row_count(problem.priors)
        } else {
            0
        };
        let mut jw_init = DMatrix::<f64>::zeros(m + n_prior_rows, p);
        let mut rw_init = DVector::<f64>::zeros(m + n_prior_rows);
        let no_prior_prob = FitProblem {
            priors: if quad_priors { problem.priors } else { &[] },
            ..problem.clone()
        };
        let mut lip = if assemble_problem_weighted_system(
            &raw_scratch.reg_vals[..m],
            &raw_scratch.reg_jacs[..m * p],
            &no_prior_prob,
            &raw_compiled,
            &raw_scratch,
            &mut jw_init,
            &mut rw_init,
        )
        .is_ok()
        {
            // 8 power-iteration steps on J_w^T J_w give a tight initial spectral-norm Lipschitz estimate
            let mut v = DVector::from_element(p, 1.0 / (p as f64).sqrt());
            let mut est = 0.0_f64;
            for _ in 0..8 {
                let u = &jw_init * &v;
                let w = jw_init.transpose() * u;
                let wn = w.norm();
                if wn <= 1e-30 {
                    break;
                }
                v = w / wn;
                est = wn;
            }
            (est + self.l2_lambda).max(1e-6)
        } else {
            (1.0 + self.l2_lambda).max(1e-6)
        };

        let mut t_fista = 1.0_f64;
        let mut prev_support: Vec<i8> = vec![0; p];
        let mut cur_support: Vec<i8> = vec![0; p];
        let mut stable_support_streak = 0_usize;
        let mut cur_total_cost = eval_problem_cost(
            &raw_scratch.reg_vals[..m],
            problem,
            &raw_compiled,
            &raw_scratch,
        )? + eval_l2_penalty(&x, &is_penalized, self.l2_lambda)
            + eval_l1_penalty(&x, &is_penalized, self.l1_lambda);

        for iter in 0..self.max_iter {
            niter = iter + 1;

            // Track signed active support stability for periodic subspace Gauss-Newton acceleration
            if self.polish_active_set {
                for j in 0..p {
                    let hit_lo =
                        lo[j].is_finite() && (x[j] - lo[j]).abs() <= 1e-11 * lo[j].abs().max(1.0);
                    let hit_hi =
                        hi[j].is_finite() && (hi[j] - x[j]).abs() <= 1e-11 * hi[j].abs().max(1.0);
                    let l1_zero = is_penalized[j] && self.l1_lambda > 0.0 && x[j].abs() <= 1e-11;
                    cur_support[j] = if l1_zero || hit_lo || hit_hi {
                        0
                    } else if x[j] >= 0.0 {
                        1
                    } else {
                        -1
                    };
                }
                if cur_support == prev_support {
                    stable_support_streak += 1;
                } else {
                    prev_support.copy_from_slice(&cur_support);
                    stable_support_streak = 0;
                }

                // Every 20 FISTA steps once active support has stabilized for >= 12 steps,
                // take one safeguarded active-subspace Gauss-Newton step and verify via FISTA KKT!
                if stable_support_streak >= 12 && iter % 20 == 0 {
                    let active_cols: Vec<usize> = (0..p).filter(|&j| cur_support[j] != 0).collect();
                    if !active_cols.is_empty()
                        && raw_compiled
                            .eval_and_jacobian(&mut raw_scratch, problem.x, &x)
                            .is_ok()
                    {
                        nfev += 1;
                        njev += 1;
                        if eval_problem_cost_and_grad(
                            &raw_scratch.reg_vals[..m],
                            &raw_scratch.reg_jacs[..m * p],
                            problem,
                            &raw_compiled,
                            &raw_scratch,
                            &mut g_smooth,
                        )
                        .is_ok()
                            && assemble_problem_weighted_system(
                                &raw_scratch.reg_vals[..m],
                                &raw_scratch.reg_jacs[..m * p],
                                &no_prior_prob,
                                &raw_compiled,
                                &raw_scratch,
                                &mut jw_init,
                                &mut rw_init,
                            )
                            .is_ok()
                        {
                            let k_s = active_cols.len();
                            let mut h_sub = DMatrix::<f64>::zeros(k_s, k_s);
                            let mut r_sub = DVector::<f64>::zeros(k_s);
                            for (a, &ja) in active_cols.iter().enumerate() {
                                let g_l2 = if is_penalized[ja] {
                                    self.l2_lambda.mul_add(x[ja], g_smooth[ja])
                                } else {
                                    g_smooth[ja]
                                };
                                let g_l1 = if is_penalized[ja] && self.l1_lambda > 0.0 {
                                    self.l1_lambda * f64::from(cur_support[ja])
                                } else {
                                    0.0
                                };
                                r_sub[a] = -(g_l2 + g_l1);
                                let col_a = jw_init.column(ja);
                                for (b, &jb) in active_cols.iter().enumerate().skip(a) {
                                    let val = col_a.dot(&jw_init.column(jb));
                                    h_sub[(a, b)] = val;
                                    h_sub[(b, a)] = val;
                                }
                                if is_penalized[ja] {
                                    h_sub[(a, a)] += self.l2_lambda;
                                }
                                h_sub[(a, a)] =
                                    1e-8f64.mul_add(h_sub[(a, a)].abs().max(1.0), h_sub[(a, a)]);
                            }
                            // Overflowing penalties (e.g. `l2_lambda` near `f64::MAX`) make the
                            // subproblem non-finite; nalgebra's SVD panics on NaN singular values.
                            let finite_sub =
                                h_sub.iter().chain(r_sub.iter()).all(|v| v.is_finite());
                            if let Some(Ok(d_sub)) = finite_sub
                                .then(|| h_sub.clone().svd(true, true).solve(&r_sub, 1e-13))
                            {
                                let mut alpha = 1.0_f64;
                                for _ls in 0..8 {
                                    let mut x_cand = x.clone();
                                    for (a, &ja) in active_cols.iter().enumerate() {
                                        let mut v =
                                            alpha.mul_add(d_sub[a], x[ja]).clamp(lo[ja], hi[ja]);
                                        if is_penalized[ja]
                                            && self.l1_lambda > 0.0
                                            && ((cur_support[ja] > 0 && v < 0.0)
                                                || (cur_support[ja] < 0 && v > 0.0))
                                        {
                                            v = 0.0;
                                        }
                                        x_cand[ja] = v;
                                    }
                                    if raw_compiled
                                        .eval(&mut raw_scratch, problem.x, &x_cand)
                                        .is_ok()
                                    {
                                        nfev += 1;
                                        if let Ok(cb) = eval_problem_cost(
                                            &raw_scratch.reg_vals[..m],
                                            problem,
                                            &raw_compiled,
                                            &raw_scratch,
                                        ) {
                                            let c_tot =
                                                cb + eval_l2_penalty(
                                                    &x_cand,
                                                    &is_penalized,
                                                    self.l2_lambda,
                                                ) + eval_l1_penalty(
                                                    &x_cand,
                                                    &is_penalized,
                                                    self.l1_lambda,
                                                );
                                            if c_tot < cur_total_cost {
                                                x = x_cand;
                                                y.copy_from_slice(&x);
                                                t_fista = 1.0;
                                                cur_total_cost = c_tot;
                                                break;
                                            }
                                        }
                                    }
                                    alpha *= 0.5;
                                }
                            }
                        }
                    }
                }
            }

            let _ = raw_compiled.eval_and_jacobian(&mut raw_scratch, problem.x, &y)?;
            nfev += 1;
            njev += 1;
            let fy_base = eval_problem_cost_and_grad(
                &raw_scratch.reg_vals[..m],
                &raw_scratch.reg_jacs[..m * p],
                problem,
                &raw_compiled,
                &raw_scratch,
                &mut g_smooth,
            )?;
            let fy = fy_base + eval_l2_penalty(&y, &is_penalized, self.l2_lambda);
            if self.l2_lambda > 0.0 {
                for j in 0..p {
                    if is_penalized[j] {
                        g_smooth[j] = self.l2_lambda.mul_add(y[j], g_smooth[j]);
                    }
                }
            }

            // Compute proximal gradient mapping norm at current iterate for callback & stopping
            let mut pg_inf = 0.0_f64;
            for j in 0..p {
                let thresh = if is_penalized[j] {
                    self.l1_lambda / lip
                } else {
                    0.0
                };
                let pj = prox_box_l1(y[j] - g_smooth[j] / lip, thresh, lo[j], hi[j]);
                pg_inf = pg_inf.max((lip * (y[j] - pj)).abs());
            }

            if problem.record_history {
                cost_history.push(cur_total_cost);
            }
            if let Some(cb) = &problem.callback {
                let info = IterationInfo {
                    iter: niter,
                    cost: cur_total_cost,
                    grad_norm: pg_inf,
                    lambda: lip,
                    nfev,
                };
                if cb(&info) == CallbackAction::Stop {
                    termination = TerminationReason::UserStopped;
                    break;
                }
            }
            if pg_inf <= self.gtol && iter > 0 {
                // The proximal gradient mapping certifies the (feasible, box-clamped) momentum
                // point `y`, not the stale iterate `x`: adopt `y` so the returned solution is the
                // one that actually satisfies the KKT stopping test.
                let y_total = fy + eval_l1_penalty(&y, &is_penalized, self.l1_lambda);
                if y_total.is_finite() {
                    x.copy_from_slice(&y);
                    cur_total_cost = y_total;
                }
                termination = TerminationReason::GradientTolerance;
                break;
            }

            // Beck-Teboulle backtracking Lipschitz search
            let mut accepted = false;
            let mut fx_smooth_next = fy;
            for _bt in 0..48 {
                let inv_l = 1.0 / lip;
                let mut lin_term = 0.0_f64;
                let mut diff_sq = 0.0_f64;
                for j in 0..p {
                    let thresh = if is_penalized[j] {
                        self.l1_lambda * inv_l
                    } else {
                        0.0
                    };
                    let xj = prox_box_l1((-inv_l).mul_add(g_smooth[j], y[j]), thresh, lo[j], hi[j]);
                    x_next[j] = xj;
                    let d = xj - y[j];
                    lin_term = g_smooth[j].mul_add(d, lin_term);
                    diff_sq = d.mul_add(d, diff_sq);
                }

                if raw_compiled
                    .eval(&mut raw_scratch, problem.x, &x_next)
                    .is_ok()
                {
                    nfev += 1;
                    if let Ok(c_base) = eval_problem_cost(
                        &raw_scratch.reg_vals[..m],
                        problem,
                        &raw_compiled,
                        &raw_scratch,
                    ) {
                        let fx_s = c_base + eval_l2_penalty(&x_next, &is_penalized, self.l2_lambda);
                        let majorizer = (0.5 * lip).mul_add(diff_sq, fy + lin_term);
                        if fx_s <= 1e-12f64.mul_add(fy.abs().max(1.0), majorizer) {
                            fx_smooth_next = fx_s;
                            accepted = true;
                            break;
                        }
                    }
                }
                lip *= 2.0;
                if lip > 1e30 {
                    break;
                }
            }

            if !accepted {
                termination = TerminationReason::Stagnated;
                break;
            }

            let next_total_cost =
                fx_smooth_next + eval_l1_penalty(&x_next, &is_penalized, self.l1_lambda);

            // Step and cost convergence tests (evaluated against actual x -> x_next transition)
            let mut max_step_rel = 0.0_f64;
            let mut restart_dot = 0.0_f64;
            for j in 0..p {
                let dx = x_next[j] - x[j];
                restart_dot = (y[j] - x_next[j]).mul_add(dx, restart_dot);
                let rel = dx.abs() / (x[j].abs() + self.xtol);
                max_step_rel = max_step_rel.max(rel);
            }

            let prev_cost = cur_total_cost;
            // Monotone FISTA safeguard (MFISTA): keep best iterate if momentum overshot
            if next_total_cost <= 1e-14f64.mul_add(cur_total_cost.abs().max(1.0), cur_total_cost) {
                cur_total_cost = next_total_cost;
            } else {
                // Fall back to pure proximal gradient step from x
                t_fista = 1.0;
                y.copy_from_slice(&x);
                continue;
            }

            // O'Donoghue & Candès (2015) adaptive gradient restart
            if restart_dot > 0.0 {
                t_fista = 1.0;
                x.copy_from_slice(&x_next);
                y.copy_from_slice(&x_next);
            } else {
                let t_next = 0.5 * (1.0 + 4.0f64.mul_add(t_fista * t_fista, 1.0).sqrt());
                let beta = (t_fista - 1.0) / t_next;
                for j in 0..p {
                    let extrap = beta.mul_add(x_next[j] - x[j], x_next[j]);
                    y[j] = extrap.clamp(lo[j], hi[j]);
                }
                x.copy_from_slice(&x_next);
                t_fista = t_next;
            }

            // Gently relax Lipschitz overestimate so steps stay bold across curved valleys
            lip = (0.9 * lip).max(1e-8);

            if max_step_rel <= self.xtol && iter > 2 {
                termination = TerminationReason::StepTolerance;
                break;
            }
            let cost_red = (prev_cost - cur_total_cost).abs();
            if cost_red <= self.ftol * prev_cost.abs().max(1e-30)
                && pg_inf <= 100.0 * self.gtol
                && iter > 4
            {
                termination = TerminationReason::CostTolerance;
                break;
            }
        }

        // Evaluate exact smooth gradient at FISTA solution `x`
        let _ = raw_compiled.eval_and_jacobian(&mut raw_scratch, problem.x, &x)?;
        nfev += 1;
        njev += 1;
        let _ = eval_problem_cost_and_grad(
            &raw_scratch.reg_vals[..m],
            &raw_scratch.reg_jacs[..m * p],
            problem,
            &raw_compiled,
            &raw_scratch,
            &mut g_smooth,
        )?;
        if self.l2_lambda > 0.0 {
            for j in 0..p {
                if is_penalized[j] {
                    g_smooth[j] = self.l2_lambda.mul_add(x[j], g_smooth[j]);
                }
            }
        }

        // Optional active-set Gauss-Newton / Fisher polish on the smooth active orthant/interior!
        if self.polish_active_set && termination != TerminationReason::UserStopped {
            let mut active_idx = Vec::new();
            let mut active_signs = Vec::new();
            for j in 0..p {
                let hit_lo =
                    lo[j].is_finite() && (x[j] - lo[j]).abs() <= 1e-11 * lo[j].abs().max(1.0);
                let hit_hi =
                    hi[j].is_finite() && (hi[j] - x[j]).abs() <= 1e-11 * hi[j].abs().max(1.0);
                let l1_j = if is_penalized[j] { self.l1_lambda } else { 0.0 };
                if l1_j > 0.0 && x[j].abs() <= 1e-11 {
                    continue;
                }
                let subg = if l1_j > 0.0 {
                    l1_j.mul_add(x[j].signum(), g_smooth[j])
                } else {
                    g_smooth[j]
                };
                if (hit_lo && subg >= 0.0) || (hit_hi && subg <= 0.0) {
                    continue;
                }
                active_idx.push(j);
                active_signs.push(if l1_j > 0.0 { x[j].signum() } else { 0.0 });
            }

            let k_act = active_idx.len();
            if k_act > 0 {
                let mut jw_full = DMatrix::<f64>::zeros(m + n_prior_rows, p);
                let mut rw_full = DVector::<f64>::zeros(m + n_prior_rows);
                let mut dummy_rhs = DVector::<f64>::zeros(p);
                let mut damp = 1e-6_f64;

                for _p_iter in 0..15 {
                    let _ = raw_compiled.eval_and_jacobian(&mut raw_scratch, problem.x, &x)?;
                    nfev += 1;
                    njev += 1;
                    let _ = eval_problem_cost_and_grad(
                        &raw_scratch.reg_vals[..m],
                        &raw_scratch.reg_jacs[..m * p],
                        problem,
                        &raw_compiled,
                        &raw_scratch,
                        &mut g_smooth,
                    )?;
                    let Ok(_) = assemble_problem_weighted_system(
                        &raw_scratch.reg_vals[..m],
                        &raw_scratch.reg_jacs[..m * p],
                        &no_prior_prob,
                        &raw_compiled,
                        &raw_scratch,
                        &mut jw_full,
                        &mut rw_full,
                    ) else {
                        break;
                    };
                    let mut h_full = jw_full.transpose() * &jw_full;
                    if !quad_priors && !problem.priors.is_empty() {
                        dummy_rhs.fill(0.0);
                        drop(add_priors_to_normal_eqs(
                            problem.priors,
                            &raw_compiled,
                            &raw_scratch,
                            &mut h_full,
                            &mut dummy_rhs,
                        ));
                    }
                    if self.l2_lambda > 0.0 {
                        for j in 0..p {
                            if is_penalized[j] {
                                g_smooth[j] = self.l2_lambda.mul_add(x[j], g_smooth[j]);
                                h_full[(j, j)] += self.l2_lambda;
                            }
                        }
                    }

                    let mut h_sub = DMatrix::<f64>::zeros(k_act, k_act);
                    let mut rhs_sub = DVector::<f64>::zeros(k_act);
                    for (a, &ja) in active_idx.iter().enumerate() {
                        let l1_grad = if active_signs[a] != 0.0 {
                            self.l1_lambda * active_signs[a]
                        } else {
                            0.0
                        };
                        rhs_sub[a] = -(g_smooth[ja] + l1_grad);
                        for (b, &jb) in active_idx.iter().enumerate() {
                            h_sub[(a, b)] = h_full[(ja, jb)];
                        }
                        let diag_scale = h_sub[(a, a)].abs().max(1.0);
                        h_sub[(a, a)] = damp.mul_add(diag_scale, h_sub[(a, a)]);
                    }
                    if rhs_sub.amax() <= self.gtol {
                        termination = TerminationReason::GradientTolerance;
                        break;
                    }
                    if !h_sub.iter().chain(rhs_sub.iter()).all(|v| v.is_finite()) {
                        break;
                    }
                    let Ok(delta_sub) = h_sub.svd(true, true).solve(&rhs_sub, 1e-13) else {
                        break;
                    };

                    // Backtrack along delta_sub while preserving orthant signs and box bounds
                    let mut alpha = 1.0_f64;
                    let mut improved = false;
                    for _ls in 0..16 {
                        let mut x_cand = x.clone();
                        for (a, &ja) in active_idx.iter().enumerate() {
                            let mut v = alpha.mul_add(delta_sub[a], x[ja]).clamp(lo[ja], hi[ja]);
                            if (active_signs[a] > 0.0 && v < 0.0)
                                || (active_signs[a] < 0.0 && v > 0.0)
                            {
                                v = 0.0;
                            }
                            x_cand[ja] = v;
                        }
                        if raw_compiled
                            .eval(&mut raw_scratch, problem.x, &x_cand)
                            .is_ok()
                        {
                            nfev += 1;
                            if let Ok(c_base) = eval_problem_cost(
                                &raw_scratch.reg_vals[..m],
                                problem,
                                &raw_compiled,
                                &raw_scratch,
                            ) {
                                let cand_tot = c_base
                                    + eval_l2_penalty(&x_cand, &is_penalized, self.l2_lambda)
                                    + eval_l1_penalty(&x_cand, &is_penalized, self.l1_lambda);
                                if cand_tot < cur_total_cost {
                                    let red = cur_total_cost - cand_tot;
                                    x = x_cand;
                                    cur_total_cost = cand_tot;
                                    damp = (damp * 0.3).max(1e-12);
                                    improved = true;
                                    if red <= self.ftol * cur_total_cost.abs().max(1e-30) {
                                        termination = TerminationReason::CostTolerance;
                                    }
                                    break;
                                }
                            }
                        }
                        alpha *= 0.5;
                    }
                    if !improved {
                        damp *= 10.0;
                        if damp > 1e8 {
                            break;
                        }
                    } else if termination == TerminationReason::CostTolerance {
                        break;
                    }
                }
            }
        }

        // Snap sub-1e-13 numerical dust on L1-penalized or zero-bounded coordinates to exact 0.0
        let _ = raw_compiled.eval_and_jacobian(&mut raw_scratch, problem.x, &x)?;
        let _ = eval_problem_cost_and_grad(
            &raw_scratch.reg_vals[..m],
            &raw_scratch.reg_jacs[..m * p],
            problem,
            &raw_compiled,
            &raw_scratch,
            &mut g_smooth,
        )?;
        if self.l2_lambda > 0.0 {
            for j in 0..p {
                if is_penalized[j] {
                    g_smooth[j] = self.l2_lambda.mul_add(x[j], g_smooth[j]);
                }
            }
        }
        for j in 0..p {
            if is_penalized[j]
                && self.l1_lambda > 0.0
                && x[j].abs() <= 1e-12
                && g_smooth[j].abs() <= self.l1_lambda * (1.0 + 1e-5)
            {
                x[j] = 0.0;
            }
            if lo[j].is_finite() && (x[j] - lo[j]).abs() <= 1e-13 * lo[j].abs().max(1.0) {
                x[j] = lo[j];
            } else if hi[j].is_finite() && (hi[j] - x[j]).abs() <= 1e-13 * hi[j].abs().max(1.0) {
                x[j] = hi[j];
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

        // Restore physical box bounds, record `at_boundary`, and project covariance onto the
        // strictly active support (zeroing both KKT-active box bounds and L1-zeroed sparse weights).
        let mut pinned = Vec::new();
        let mut frozen_cols = Vec::new();
        for (j, name) in free_names.iter().enumerate() {
            if let Ok(entry) = report.params.get_mut(name.as_str()) {
                entry.min = lo[j];
                entry.max = hi[j];
                entry.value = x[j];
            }
            let hit_lo = lo[j].is_finite() && (x[j] - lo[j]).abs() <= 1e-12 * lo[j].abs().max(1.0);
            let hit_hi = hi[j].is_finite() && (hi[j] - x[j]).abs() <= 1e-12 * hi[j].abs().max(1.0);
            if hit_lo || hit_hi {
                pinned.push(name.clone());
            }
            let l1_j = if is_penalized[j] { self.l1_lambda } else { 0.0 };
            let l1_frozen = l1_j > 0.0 && x[j] == 0.0 && g_smooth[j].abs() <= l1_j * (1.0 + 1e-5);
            let subg = if l1_j > 0.0 && x[j] != 0.0 {
                l1_j.mul_add(x[j].signum(), g_smooth[j])
            } else {
                g_smooth[j]
            };
            let box_frozen = (hit_lo && subg >= 0.0) || (hit_hi && subg <= 0.0);
            if l1_frozen || box_frozen {
                frozen_cols.push(j);
            }
        }
        report.at_boundary = pinned;
        report.compiled.source_params = report.params.clone();
        if !frozen_cols.is_empty() {
            project_active_free_columns_covariance(&mut report, &frozen_cols, &raw_scratch);
        }
        let reg_pen = eval_l1_penalty(&x, &is_penalized, self.l1_lambda)
            + eval_l2_penalty(&x, &is_penalized, self.l2_lambda);
        report.objective_cost = 2.0f64.mul_add(reg_pen, report.objective_cost);
        if !report.objective_cost.is_finite() || cost_history.iter().any(|c| !c.is_finite()) {
            // A finite but enormous `l1_lambda` / `l2_lambda` can overflow the penalized objective.
            return Err(FitError::NonFiniteEvaluation);
        }
        report.cost_history = cost_history;
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use crate::expr::Model;
    use crate::models::Gaussian;
    use crate::params::{Parameter, Parameters};
    use crate::report::TerminationReason;

    use super::NnlsLasso;

    /// Regression (fuzz Target 08): FISTA certified `GradientTolerance` from the proximal
    /// gradient mapping at the extrapolated momentum point `y` but returned the stale iterate
    /// `x`, so a poorly-scaled basis column kept a non-zero amplitude violating L1 KKT.
    #[test]
    fn gradient_tolerance_returns_certified_iterate_satisfying_kkt() {
        let x = [
            -7.085_011_835_507_021_5,
            -6.981_331_283_114_545,
            -6.212_290_295_911_155_4,
            -6.208_819_950_543_464,
            -6.153_444_776_560_974,
            -0.298_538_913_812_507_1,
            0.224_406_608_435_282_48,
            0.504_615_986_740_283_9,
            2.157_927_280_876_571_7,
            2.421_725_175_001_616_7,
            2.641_055_870_751_696_2,
            3.339_408_388_672_567_6,
            7.855_061_979_461_397,
        ];
        let y = [
            0.009_662_830_779_911_348,
            -0.019_305_966_010_504_102,
            -0.000_951_756_814_842_994_1,
            -0.043_365_209_900_960_54,
            0.047_184_295_733_352_68,
            0.122_879_876_520_213_64,
            0.024_140_756_352_865_38,
            -0.003_817_796_590_782_568_7,
            0.031_547_934_921_640_75,
            -0.039_884_469_475_870_06,
            -0.033_974_250_774_760_03,
            -0.036_086_075_241_217_94,
            -0.017_235_060_595_515_12,
        ];
        let basis = [
            (
                "b0_",
                2.969_604_264_486_762_6,
                -2.844_090_659_363_945,
                0.913_850_552_517_138_8,
            ),
            (
                "b1_",
                2.216_928_916_081_093_4,
                2.821_392_528_546_731_6,
                0.589_920_169_248_009_4,
            ),
        ];
        let mut params = Parameters::new();
        let mut model: Option<Model<f64>> = None;
        for (pfx, amp, center, sigma) in basis {
            let mut pa = Parameter::new(format!("{pfx}amplitude"), amp);
            pa.bounds(0.0, f64::INFINITY).expect("valid bounds");
            params.insert(pa).expect("distinct");
            for (nm, v) in [("center", center), ("sigma", sigma)] {
                let mut pf = Parameter::new(format!("{pfx}{nm}"), v);
                pf.vary(false);
                params.insert(pf).expect("distinct");
            }
            let leaf = Model::leaf(Gaussian::new(pfx));
            model = Some(match model {
                Some(m) => m + leaf,
                None => leaf,
            });
        }
        let model = model.expect("two leaves");
        let (l1, l2) = (0.496_236_620_619_881_16, 0.005_253_215_096_569_896_5);
        let mut solver = NnlsLasso::elastic_net(l1, l2);
        solver.max_iter = 20;
        solver.polish_active_set = false;
        let rep = model
            .fit(&params, &x, &y)
            .solver(solver)
            .run()
            .expect("fit");
        assert!(
            rep.termination.is_converged(),
            "expected converged termination, got {:?}",
            rep.termination
        );

        for (pfx, _, center, sigma) in basis {
            let a = rep
                .value(format!("{pfx}amplitude").as_str())
                .expect("present");
            assert!(a >= 0.0);
            // Independent KKT check: g = -b^T r + l1 + l2 * a with b the unit Gaussian basis.
            let mut g_data = 0.0_f64;
            for (&xi, &yi) in x.iter().zip(y.iter()) {
                let mut f = 0.0_f64;
                for (pfx2, _, c2, s2) in basis {
                    let a2 = rep
                        .value(format!("{pfx2}amplitude").as_str())
                        .expect("present");
                    let z = (xi - c2) / s2;
                    f = a2.mul_add((-0.5 * z * z).exp(), f);
                }
                let z = (xi - center) / sigma;
                g_data = (-0.5 * z * z).exp().mul_add(f - yi, g_data);
            }
            let g = l2.mul_add(a, g_data + l1);
            if a > 0.0 {
                assert!(
                    g.abs() <= 1e-6,
                    "{pfx}: a={a} g={g} ({:?})",
                    rep.termination
                );
            } else {
                assert!(g >= -1e-6, "{pfx}: a={a} g={g} ({:?})", rep.termination);
            }
        }
        assert_ne!(rep.termination, TerminationReason::UserStopped);
    }

    /// Regression (fuzz Target 08): a finite but enormous `l1_lambda` (e.g. `f64::MAX`) overflowed
    /// the reported penalized objective to `inf` inside an `Ok(FitReport)`.
    #[test]
    fn overflowing_penalty_never_leaks_non_finite_objective_into_ok() {
        let x: Vec<f64> = (0..8).map(f64::from).collect();
        let y: Vec<f64> = x.iter().map(|&xi| 0.5_f64.mul_add(xi, 1.0)).collect();
        let model = Model::leaf(crate::models::Linear::new("l_"));
        let mut params = Parameters::new();
        params
            .insert(Parameter::new("l_slope", 2.0))
            .expect("distinct");
        params
            .insert(Parameter::new("l_intercept", -3.0))
            .expect("distinct");
        for (l1, l2) in [(f64::MAX, 0.0), (0.0, f64::MAX), (f64::MAX, f64::MAX)] {
            let mut solver = NnlsLasso::elastic_net(l1, l2);
            solver.max_iter = 15;
            if let Ok(rep) = model.fit(&params, &x, &y).solver(solver).run() {
                assert!(
                    rep.objective_cost().is_finite(),
                    "l1={l1:e} l2={l2:e}: objective_cost={}",
                    rep.objective_cost()
                );
                assert!(rep.cost_history.iter().all(|c| c.is_finite()));
            }
        }
    }
}
